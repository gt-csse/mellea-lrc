"""Attribute native short citations while preserving the discovery checkpoint."""

import pytest
from pydantic import ValidationError

from mellea_lrc.extraction import attribute_short_citations, discover_short_citations
from mellea_lrc.extraction.attribute_short_citations import SUBSTAGE
from mellea_lrc.extraction.discover_short_citations import SUBSTAGE as DISCOVERY
from mellea_lrc.model import Document, PreprocessedDocument, PreprocessingMetadata, SourceMetadata
from mellea_lrc.model.citations import IdCitation, latest
from mellea_lrc.model.citations.short import AttributionResult
from mellea_lrc.workflows import grow_roots

_ALPHA = "Alpha v. Beta, 347 U.S. 483 (1954). "
_GAMMA = "Gamma v. Delta, 347 U.S. 639 (1954). "


def _discover(text: str) -> Document:
    source = PreprocessedDocument(
        text=text,
        source_metadata=SourceMetadata(path="filing.txt"),
        preprocessing_metadata=PreprocessingMetadata(),
    )
    return discover_short_citations(grow_roots(Document.from_preprocessed(source)))


def test_attribution_resolves_each_short_form_and_replays_discovery():
    discovered = _discover(
        _ALPHA + "See Alpha, 347  U. S. at 489–90. Id. at 490. Alpha, supra, at 491. Ibid."
    )
    result = attribute_short_citations(discovered)

    assert result.full_locators == discovered.full_locators
    assert result.roots == discovered.roots
    (root,) = result.roots
    for before, after in zip(discovered.short_citations, result.short_citations, strict=True):
        assert after.locator == before.locator
        assert after.pin_cite == before.pin_cite
        assert after.site_span == before.site_span
        assert latest(after.root_id) == root.id
        (decision,) = after.attributions
        assert decision.result is AttributionResult.ATTACHED
        assert decision.candidate_root_ids == (root.id,)
        assert decision.node_id == after.root_id[-1].node_id == after.nodes[-1].id

    restored = Document.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.get_substage(DISCOVERY) == discovered
    assert attribute_short_citations(restored.get_substage(DISCOVERY)) == result


def test_reporter_ambiguity_is_visible_and_written_name_can_resolve_it():
    result = attribute_short_citations(
        _discover(_ALPHA + _GAMMA + "See 347 U.S. at 490. Id. at 491. See Alpha, 347 U.S. at 492.")
    )
    alpha, gamma = result.roots
    ambiguous, after_ambiguous, named = result.short_citations
    assert ambiguous.attributions[-1].candidate_root_ids == (alpha.id, gamma.id)
    assert ambiguous.attributions[-1].result is AttributionResult.UNRESOLVED
    assert latest(ambiguous.root_id) is None
    assert after_ambiguous.attributions[-1].candidate_root_ids == ()
    assert latest(after_ambiguous.root_id) is None
    assert latest(named.root_id) == alpha.id
    assert named.attributions[-1].reason == "Unique preceding reporter and case-name match"


def test_unique_reporter_attribution_identifies_the_evidence_used():
    result = attribute_short_citations(_discover(_ALPHA + "See 347 U.S. at 490."))
    (short,) = result.short_citations

    assert latest(short.root_id) == result.roots[0].id
    assert short.attributions[-1].reason == "Unique preceding reporter match"


@pytest.mark.parametrize("interruption", ["42 U.S.C. § 1983.", "Unknown, supra, at 29."])
def test_id_does_not_jump_across_a_noncase_or_unresolved_citation(interruption):
    result = attribute_short_citations(_discover(_ALPHA + f"Id. at 484. {interruption} Id. at 485."))
    ids = [citation for citation in result.short_citations if isinstance(citation, IdCitation)]

    assert latest(ids[0].root_id) == result.roots[0].id
    assert latest(ids[1].root_id) is None


def test_named_attribution_uses_preceding_roots_only():
    result = attribute_short_citations(_discover("See Alpha, supra, at 490. Id. at 491. " + _ALPHA))

    assert result.roots
    assert all(
        citation.attributions[-1].result is AttributionResult.UNRESOLVED
        for citation in result.short_citations
    )


def test_empty_attribution_commits_and_requires_committed_inputs():
    discovered = _discover("No authorities are cited.")
    with pytest.raises(ValueError, match="Form roots and discover"):
        attribute_short_citations(discovered.get_stage("grow_roots.form_root_groups"))

    result = attribute_short_citations(discovered)
    assert result.substage_runs == (*discovered.substage_runs, SUBSTAGE)
    assert not result.short_citations
    with pytest.raises(ValueError, match="already completed"):
        attribute_short_citations(result)


def test_document_rejects_short_attachment_to_missing_full_root():
    result = attribute_short_citations(_discover(_ALPHA + "Id."))
    payload = result.model_dump(mode="python")
    short = payload["citations"][-1]
    short["root_id"][-1]["value"] = "missing"
    short["attributions"][-1]["candidate_root_ids"] = ("missing",)
    with pytest.raises(ValidationError, match="unknown root"):
        Document.model_validate(payload)
