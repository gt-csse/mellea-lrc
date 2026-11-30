"""Discover three short forms without changing full-citation checkpoints."""

import pytest
from pydantic import ValidationError

from mellea_lrc.extraction import discover_short_citations
from mellea_lrc.extraction.discover_short_citations import SUBSTAGE
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata, Span
from mellea_lrc.model.citations import IdCitation, ShortReporterCitation, SupraCitation
from mellea_lrc.model.citations.fields import PinCiteKind
from mellea_lrc.workflows import grow_roots


def _document(text: str) -> Document:
    return Document.from_preprocessed(
        PreprocessedDocument(
            text=text,
            source_metadata=SourceMetadata(path="filing.txt"),
            preprocessing_metadata=PreprocessingMetadata(),
        )
    )


def test_discovery_records_exact_native_occurrences_and_replays_earlier_roots():
    source = (
        "Alpha v. Beta, 347 U.S. 483 (1954). See Alpha, 347  U. S. at 489–90; "
        "Id. at 490; Alpha, 12 supra note 3, at 491. Ibid."
    )
    roots = grow_roots(_document(source))
    result = discover_short_citations(roots)
    short, reference, named, ibid = result.short_citations

    assert isinstance(short, ShortReporterCitation)
    assert isinstance(reference, IdCitation)
    assert isinstance(named, SupraCitation)
    assert isinstance(ibid, IdCitation)
    assert short.locator[0].get_normalized().edition == "U.S."
    assert reference.locator[0].get_normalized().keyword == "id"
    assert named.locator[0].get_normalized().antecedent == "Alpha"
    assert named.locator[0].get_normalized().volume == 12
    assert ibid.locator[0].get_normalized().keyword == "ibid"

    quotes = ["347  U. S. at 489–90", "Id. at 490", "Alpha, 12 supra note 3, at 491.", "Ibid."]
    pinpoints = ["489–90", "490", "491"]
    for citation, quote in zip(result.short_citations, quotes, strict=True):
        start = source.index(quote)
        assert citation.site_span == Span(start, start + len(quote))
        assert citation.locator[0].quote == quote
        assert citation.locator[0].node_id == citation.nodes[0].id
        assert citation.nodes[0].substage == SUBSTAGE
    for citation, quote in zip((short, reference, named), pinpoints, strict=True):
        (pinpoint,) = citation.pin_cite
        assert pinpoint.quote == quote
        assert source[pinpoint.span.start : pinpoint.span.end] == quote
        assert pinpoint.node_id == citation.nodes[0].id
    assert ibid.pin_cite is None
    assert (short.get_pin_cite()[0].first, short.get_pin_cite()[0].last) == (489, 490)

    assert result.full_locators == roots.full_locators
    assert result.roots == roots.roots
    assert result.colocations == roots.colocations
    assert result.stage_runs == roots.stage_runs
    assert result.substage_runs == (*roots.substage_runs, SUBSTAGE)

    restored = Document.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.get_stage("grow_roots.form_root_groups") == roots
    assert restored.get_substage(SUBSTAGE) == result
    assert discover_short_citations(restored.get_stage("grow_roots.form_root_groups")) == result
    assert grow_roots(restored) == restored


@pytest.mark.parametrize(
    ("source", "quotes", "pinpoints"),
    (
        ("Id. 4 That is a footnote.", ["Id."], [None]),
        ("Ibid . ¶¶ 12–14.", ["Ibid . ¶¶ 12–14"], ["¶¶ 12–14"]),
        ("Id at 8.", ["Id at 8"], ["8"]),
        ("Id. at 5, 200 F.3d 2 (2001).", ["Id. at 5"], ["5"]),
        ("Id. at 5, 42 U.S.C. § 1983.", ["Id. at 5"], ["5"]),
        ("347 U.S. at p. 489–90, 200 F.3d 2 (2001).", ["347 U.S. at p. 489–90"], ["489–90"]),
        ("Smith, supra, at 5, 200 F.3d 2 (2001).", ["Smith, supra, at 5"], ["5"]),
    ),
)
def test_short_pinpoint_respects_written_joins_and_neighboring_authorities(source, quotes, pinpoints):
    result = discover_short_citations(_document(source))
    assert [citation.locator[0].quote for citation in result.short_citations] == quotes
    assert [
        citation.pin_cite[0].quote if citation.pin_cite else None for citation in result.short_citations
    ] == pinpoints
    if "¶" in source:
        assert result.short_citations[0].get_pin_cite()[0].kind is PinCiteKind.PARAGRAPH


@pytest.mark.parametrize(
    "source",
    (
        "supra Part III.",
        "See supra Section 2.",
        "supra, at 5.",
        "See supra.",
        "The sections apply. See supra.",
        "See Section 2. See supra.",
        "The staff ID confirms access.",
    ),
)
def test_discovery_skips_unanchored_and_noncitation_uses(source):
    document = discover_short_citations(_document(source))
    assert not document.citations
    assert document.substage_runs == (SUBSTAGE,)


def test_duplicate_discovery_fails_and_pending_run_cannot_be_committed():
    initial = _document("Id. at 5.")
    result = discover_short_citations(initial)
    with pytest.raises(ValueError, match="already completed"):
        discover_short_citations(result)
    pending = initial.add_citation(result.citations[0])
    with pytest.raises(ValueError, match="pending"):
        discover_short_citations(pending)


def test_loading_rejects_a_pinpoint_outside_its_short_citation():
    source = "Earlier page 490. Id. at 490."
    result = discover_short_citations(_document(source))
    payload = result.model_dump(mode="python")
    pinpoint = payload["citations"][0]["pin_cite"][0]
    offset = source.index("490")
    pinpoint["span"] = {"start": offset, "end": offset + 3}
    with pytest.raises(ValidationError, match="inside its short citation span"):
        Document.model_validate(payload)
