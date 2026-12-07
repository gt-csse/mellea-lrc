"""Check saved third-party body evidence, bounds, and retrospective eligibility."""

from datetime import date
from io import BytesIO

import pytest
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from mellea_lrc.courtlistener import CourtListenerError
from mellea_lrc.courtlistener.search import normalize_search_payload
from mellea_lrc.govinfo.client import GovInfoError, GovInfoGranulesPage, GovInfoSearchPage
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations.body_evidence import BODY_SUBSTAGES, BodySource
from mellea_lrc.model.citations.judgments import IdentityVerdict
from mellea_lrc.workflows import grow_roots
from mellea_lrc.workflows.retrieve_locator_body_evidence import retrieve_locator_body_evidence

_CUTOFF = date(2025, 4, 18)
_LOCATOR = "2021 WL 3081160"
_PARAGRAPH = "The independent opinion considered whether the contract provision applied. "


def _rooted(text=f"Acme v. Reed, {_LOCATOR} (D. Mass. 2021)."):
    return grow_roots(
        Document.from_preprocessed(
            PreprocessedDocument(
                text=text,
                source_metadata=SourceMetadata(path="filing.txt"),
                preprocessing_metadata=PreprocessingMetadata(),
            )
        )
    )


class _CourtListener:
    def __init__(self, *, opinions=(), filings=(), records=None, failure=None):
        self.hits = {"o": opinions, "rd": filings}
        self.records = records or {}
        self.failure = failure
        self.calls = []

    def search(self, query, search_type, cursor=None):
        self.calls.append(("search", search_type, query, cursor))
        if self.failure is not None:
            raise self.failure
        results = self.hits[search_type]
        return normalize_search_payload(
            {"count": len(results), "results": list(results), "retained_provider_field": 7},
            query=query,
            search_type=search_type,
            semantic=False,
        )

    def get_opinion_body_record(self, identifier):
        self.calls.append(("opinion", identifier))
        return self.records[identifier]

    def get_recap_document(self, identifier):
        self.calls.append(("recap", identifier))
        return self.records[identifier]


class _GovInfo:
    def __init__(self, *, rows=(), listings=None, records=None, failure=None):
        self.rows = tuple(rows)
        self.listings = listings or {}
        self.records = records or {}
        self.failure = failure
        self.calls = []

    def search(self, query, *, offset_mark, page_size, result_level):
        self.calls.append(("search", query, result_level))
        if self.failure is not None:
            raise self.failure
        payload = {"count": len(self.rows), "results": list(self.rows)}
        return GovInfoSearchPage(payload, self.rows, len(self.rows), None)

    def list_granules(self, package_id, *, offset_mark, page_size):
        self.calls.append(("list", package_id))
        entries = tuple(self.listings[package_id])
        return GovInfoGranulesPage(
            {"count": len(entries), "granules": list(entries)}, entries, len(entries), None
        )

    def get_granule_summary(self, package_id, granule_id):
        self.calls.append(("summary", granule_id))
        return {"packageId": package_id, "granuleId": granule_id, **self.records[granule_id]}

    def download_granule_pdf(self, package_id, granule_id):
        self.calls.append(("pdf", granule_id))
        return _pdf(f"{_PARAGRAPH} See Acme v. Reed, {_LOCATOR}.")


def _pdf(text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=600, height=800)
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {
                    NameObject("/F1"): DictionaryObject(
                        {
                            NameObject("/Type"): NameObject("/Font"),
                            NameObject("/Subtype"): NameObject("/Type1"),
                            NameObject("/BaseFont"): NameObject("/Helvetica"),
                        }
                    )
                }
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 10 740 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_opinion_and_recap_cutoff_require_document_dates_and_fetched_text():
    initial = _rooted()
    client = _CourtListener(
        opinions=[
            {"id": 90, "cluster_id": 90, "dateFiled": "2021-01-01", "opinions": [{"id": 1}, {"id": 2}]},
            {
                "id": 91,
                "cluster_id": 91,
                "dateFiled": "2026-03-31",
                "opinions": [{"id": 3}],
                "snippet": "A later sanctions order describing nonexistent citations",
            },
            {"id": 92, "cluster_id": 92, "dateFiled": "2024-01-01", "opinions": [{"id": 4}]},
        ],
        filings=[{"id": 6, "dateFiled": "2020-01-01"}, {"id": 7, "entryDateFiled": "2025-04-17"}],
        records={
            "1": {
                "id": 1,
                "cluster_id": 90,
                "date_filed": "2024-04-18",
                "plain_text": f"{_PARAGRAPH}See {_LOCATOR} at *2.",
            },
            "2": {"id": 2, "cluster_id": 90, "plain_text": f"{_PARAGRAPH}See {_LOCATOR}."},
            "3": {"id": 3, "cluster_id": 91, "plain_text": f"Later sanctions for the citation {_LOCATOR}."},
            "4": {"id": 4, "cluster_id": 92, "plain_text": "An opinion with no visible anchor."},
            "6": {"id": 6, "plain_text": f"{_PARAGRAPH}See {_LOCATOR}."},
            "7": {"id": 7, "plain_text": f"The defendant relies on {_LOCATOR} in this earlier motion."},
        },
    )
    checkpoints = []
    result = retrieve_locator_body_evidence(
        initial,
        retrospective_date=_CUTOFF,
        courtlistener_client=client,
        govinfo_client=_GovInfo(),
        checkpoint=checkpoints.append,
    )
    (root,) = result.roots
    opinions, filings, govinfo = root.body_searches
    assert [entry.body_id for entry in opinions.evidence] == ["1"]
    assert [entry.body_id for entry in filings.evidence] == ["7"]
    assert opinions.evidence[0].date_basis == "opinion.date_filed"
    assert filings.evidence[0].date_basis == "search.entryDateFiled"
    assert [(item.item_id, item.failure_type) for item in opinions.failures] == [
        ("2", "ineligible_issue_date"),
        ("3", "ineligible_issue_date"),
        ("4", "no_independent_anchor"),
    ]
    assert filings.failures[0].failure_type == "ineligible_issue_date"
    assert "sanctions" in opinions.attempts[0].pages[0]["results"][1]["snippet"]
    assert opinions.attempts[0].pages[0]["retained_provider_field"] == 7
    assert all("sanctions" not in item.excerpt for item in opinions.evidence)
    assert not govinfo.evidence and root.identity_judgments == ()
    saved = Document.model_validate_json(result.model_dump_json())
    assert saved == result
    for observed, substage in zip(checkpoints, BODY_SUBSTAGES.values(), strict=True):
        assert saved.get_substage(substage) == observed
    seen = list(client.calls)
    assert (
        retrieve_locator_body_evidence(saved, retrospective_date=_CUTOFF, courtlistener_client=client)
        == saved
    )
    assert client.calls == seen
    with pytest.raises(ValueError, match="cutoff differs"):
        retrieve_locator_body_evidence(saved, retrospective_date=date(2026, 1, 1))
    tampered = saved.model_dump(mode="json")
    tampered["citations"][0]["body_searches"][0]["evidence"][0]["issued_on"] = "2026-03-31"
    with pytest.raises(ValidationError, match="retrospective cutoff"):
        Document.model_validate(tampered)


def test_govinfo_downloads_only_individually_eligible_opinions():
    package = "USCOURTS-mad-1_20-cv-12345"
    client = _GovInfo(
        rows=[{"packageId": package, "dateIssued": "2019-11-01"}],
        listings={package: [{"granuleId": f"{package}-{suffix}"} for suffix in ("0", "1", "2")]},
        records={
            f"{package}-0": {"dateIssued": "2024-11-01"},
            f"{package}-1": {"dateIssued": "2026-03-31"},
            f"{package}-2": {"lastModified": "2021-01-01"},
        },
    )
    result = retrieve_locator_body_evidence(
        _rooted(), retrospective_date=_CUTOFF, courtlistener_client=_CourtListener(), govinfo_client=client
    )
    govinfo = result.roots[0].body_searches[-1]
    (evidence,) = govinfo.evidence
    assert evidence.body_id == f"{package}-0"
    assert evidence.excerpt[evidence.anchor_span.start : evidence.anchor_span.end] == _LOCATOR
    assert evidence.issued_on == date(2024, 11, 1)
    assert evidence.date_basis == "granule.dateIssued"
    assert [entry for entry in client.calls if entry[0] == "pdf"] == [("pdf", f"{package}-0")]
    assert len(govinfo.discovery_pages) == 1
    assert {item.item_id for item in govinfo.failures} == {f"{package}-1", f"{package}-2"}


def test_exhausted_cooldown_defers_other_roots_and_courtlistener_routes():
    initial = _rooted(
        f"Acme v. Reed, {_LOCATOR} (D. Mass. 2021). Other v. Jones, 2022 WL 3095512 (D. Mass. 2022)."
    )
    courtlistener = _CourtListener(
        failure=CourtListenerError(
            "Quota reached",
            failure_type="api_limit",
            upstream_status_code=429,
            retry_after=3600,
        )
    )
    govinfo = _GovInfo(
        failure=GovInfoError(
            "Quota reached", failure_type="http_error", upstream_status_code=429, retry_after_seconds=7200
        )
    )
    result = retrieve_locator_body_evidence(
        initial, courtlistener_client=courtlistener, govinfo_client=govinfo
    )
    assert len(courtlistener.calls) == len(govinfo.calls) == 1
    first, second = result.roots
    assert first.body_searches[0].attempts[0].failure.retry_after_seconds == 3600
    assert first.body_searches[1].failures[0].failure_type == "deferred_by_cooldown"
    assert first.body_searches[2].attempts[0].failure.retry_after_seconds == 7200
    assert [item.failures[0].retry_after_seconds for item in second.body_searches] == [3600, 3600, 7200]


def test_body_search_does_not_corroborate_a_copy_of_the_filing():
    initial = _rooted()
    client = _CourtListener(
        opinions=[{"opinions": [{"id": 1}]}], records={"1": {"id": 1, "plain_text": initial.text}}
    )
    result = retrieve_locator_body_evidence(initial, courtlistener_client=client, govinfo_client=_GovInfo())
    assert not result.roots[0].body_searches[0].evidence


def test_definitive_root_verdicts_need_no_search_requests():
    initial = _rooted()
    name = "verify_identity"
    recorded = initial.roots[0].record(name).with_identity_judgment(IdentityVerdict.CORRECT_IDENTITY)
    judged = initial.replace_citation(recorded).complete_substage(name)
    courtlistener, govinfo = _CourtListener(), _GovInfo()
    result = retrieve_locator_body_evidence(
        judged, courtlistener_client=courtlistener, govinfo_client=govinfo
    )
    assert not courtlistener.calls and not govinfo.calls
    assert result.roots == judged.roots
    assert result.substage_runs[-3:] == tuple(BODY_SUBSTAGES[item] for item in BodySource)


def test_govinfo_retains_incomplete_search_and_granule_pagination():
    package = "USCOURTS-mad-1_20-cv-12345"

    class _PartialGovInfo(_GovInfo):
        def search(self, query, *, offset_mark, page_size, result_level):
            rows = ({"packageId": package},)
            return GovInfoSearchPage({"results": list(rows), "count": 3}, rows, 3, None)

        def list_granules(self, package_id, *, offset_mark, page_size):
            return GovInfoGranulesPage({"granules": [], "count": 2}, (), 2, None)

    result = retrieve_locator_body_evidence(
        _rooted(), courtlistener_client=_CourtListener(), govinfo_client=_PartialGovInfo()
    )
    search = result.roots[0].body_searches[-1]
    assert search.attempts[0].failure.failure_type == "incomplete_pagination"
    assert search.failures[0].failure_type == "incomplete_pagination"
    assert search.discovery_pages == ({"granules": [], "count": 2},)


def test_undetermined_docket_root_searches_only_its_latest_number():
    filing = "Acme Company v. Reed, Case No. 2:31-cv-45821 (D. Mass. July 6, 2032)."
    initial = _rooted(filing)
    root = initial.roots[0]
    name = "verify_identity"
    recorded = root.record(name).with_identity_judgment(IdentityVerdict.UNDETERMINED)
    decided = initial.replace_citation(recorded).complete_substage(name)
    client = _CourtListener(
        filings=[{"id": 17}],
        records={"17": {"id": 17, "plain_text": f"{_PARAGRAPH}See No. 2:31-cv-45821."}},
    )
    result = retrieve_locator_body_evidence(decided, courtlistener_client=client, govinfo_client=_GovInfo())
    assert client.calls[0][2] == '"2:31-cv-45821"'
    (evidence,) = result.roots[0].body_searches[1].evidence
    assert evidence.excerpt[evidence.anchor_span.start : evidence.anchor_span.end] == "2:31-cv-45821"
    assert result.roots[0].identity_judgments == (recorded.identity_judgments[0],)
