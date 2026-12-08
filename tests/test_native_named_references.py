"""Named references preserve written fields, ambiguity, and source chronology."""

import pytest
from pydantic import ValidationError

from mellea_lrc.extraction import attribute_short_citations, discover_short_citations
from mellea_lrc.extraction.discover_short_citations import SUBSTAGE as DISCOVERY
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata, Span
from mellea_lrc.model.citations import ReferenceCitation, ShortReporterCitation, SupraCitation, latest
from mellea_lrc.model.citations.fields import PinCiteKind
from mellea_lrc.model.citations.short import AttributionResult
from mellea_lrc.workflows import grow_roots

_ALPHA = "Alpha v. Beta, 347 U.S. 483 (1954). "


def _roots(text: str) -> Document:
    source = PreprocessedDocument(
        text=text,
        source_metadata=SourceMetadata(path="filing.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )
    return grow_roots(Document.from_preprocessed(source))


def test_named_reference_keeps_source_spans_and_can_attach_forward():
    source = "See Alpha at 486. Id. at 487. " + _ALPHA + "Alpha, ¶¶ 12–14. Id."
    discovered = discover_short_citations(_roots(source))
    result = attribute_short_citations(discovered)
    forward, first_id, later, second_id = result.short_citations
    assert isinstance(forward, ReferenceCitation)
    assert forward.locator == forward.case_name
    assert forward.case_name[0].span == Span(4, 9)
    assert forward.pin_cite[0].span == Span(13, 16)
    assert forward.site_span == Span(4, 16)
    assert forward.pin_cite[0].node_id == forward.case_name[0].node_id == forward.nodes[0].id
    assert latest(forward.root_id) == result.roots[0].id
    assert latest(first_id.root_id) is None
    assert latest(second_id.root_id) == result.roots[0].id
    assert later.get_pin_cite()[0].kind is PinCiteKind.PARAGRAPH

    restored = Document.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.get_substage(DISCOVERY) == discovered
    assert attribute_short_citations(restored.get_substage(DISCOVERY)) == result


def test_ambiguous_name_retains_each_root_and_stops_id_chain():
    source = _ALPHA + "Alpha v. Gamma, 348 U.S. 500 (1955). Alpha at 505. Id."
    result = attribute_short_citations(discover_short_citations(_roots(source)))
    named, subsequent = result.short_citations
    assert isinstance(named, ReferenceCitation)
    assert named.attributions[0].candidate_root_ids == tuple(sorted(root.id for root in result.roots))
    assert named.attributions[0].result is AttributionResult.UNRESOLVED
    assert latest(named.root_id) is None
    assert latest(subsequent.root_id) is None


def test_other_short_forms_keep_exact_names_without_duplicate_reference_sites():
    source = _ALPHA + "Alpha 5. Alphabet at 5. Alpha, supra, at 491. See Alpha, 347 U.S. at 490."
    result = attribute_short_citations(discover_short_citations(_roots(source)))
    supra, short = result.short_citations
    assert isinstance(supra, SupraCitation)
    assert isinstance(short, ShortReporterCitation)
    for citation, start in zip(
        (supra, short), (source.index("Alpha, supra"), source.rindex("Alpha")), strict=True
    ):
        (reading,) = citation.case_name
        assert reading.quote == "Alpha"
        assert reading.span == Span(start, start + 5)
        assert reading.node_id == citation.attributions[0].node_id
        assert latest(citation.root_id) == result.roots[0].id


def test_longer_name_and_failed_pin_normalization_are_preserved():
    text = (
        "Alpha Services, Inc. v. Beta, 347 U.S. 483 (1954). "
        "Alpha Services, Inc. at 487. Alpha Services at 495-490."
    )
    complete, fragment = discover_short_citations(_roots(text)).short_citations
    assert complete.locator[0].quote == "Alpha Services, Inc."
    assert fragment.locator[0].quote == "Alpha Services"
    assert fragment.pin_cite[0].quote == "495-490"
    assert not fragment.pin_cite[0].normalizable


def test_a_cleared_name_is_not_a_discovery_alias():
    original = _roots(_ALPHA + "See Alpha at 489.")
    cleared = original.roots[0].record("clear_name").with_case_name_not_stated()
    document = original.replace_citation(cleared).complete_substage("clear_name")
    assert discover_short_citations(document).short_citations == ()


def test_loading_rejects_a_named_reference_with_no_explicit_pin_join():
    discovered = discover_short_citations(_roots(_ALPHA + "See Alpha at 489."))
    payload = discovered.model_dump(mode="python")
    payload["text"] = discovered.text.replace("Alpha at 489", "Alpha on 489")
    with pytest.raises(ValidationError, match="explicit pinpoint immediately after its name"):
        Document.model_validate(payload)
