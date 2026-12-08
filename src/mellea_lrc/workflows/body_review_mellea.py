"""Run body identity review with the native structured review journal."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from mellea_lrc.model.citations.body_evidence import (
    BODY_REVIEW,
    BodyCorroborationDecision,
    BodyCorroborationResult,
)

if TYPE_CHECKING:
    from mellea import MelleaSession

    from mellea_lrc.workflows.body_review_context import BodyReviewContext

_PREFIX = """Review whether an independent opinion or filing uses the supplied citation's reporter or docket locator. Every excerpt was found by that locator in fetched body text; a search hit or title alone is not evidence. The source IDs identify providers, not which answer is preferred. Examine all supplied excerpts and choose the most informative grounded occurrence, or decline with a specific reason. A challenge can be more informative than a routine citation, but first check that it challenges this citation's identity rather than a proposition, pinpoint, or another occurrence. A copy of the source filing is not independent evidence.

Read how the independent document treats that occurrence. It may cite the authority, explicitly identify the citation as nonexistent or incorrect, or merely quote/mention it without taking a position. A citation repeated in a list of errors is not corroboration. Set treatment accordingly and explain your choice. Copy the whole citation itself into citation_quote, including its written case name, locator, court and date where present. Keep surrounding discussion out of citation_quote. If the surrounding words explain its treatment, copy a short, exact fragment into context_quote; this is required when treatment is explicitly_disputes. A table heading can supply that context when it clearly governs the selected row. Do not apply a heading to an unrelated row. Read the four fields literally from citation_quote into third_party; use null for a field absent there. A locator is the base reporter or docket identifier, not an attached pinpoint page or star page; compare pinpoints separately from root identity.

Reread the source filing independently into filing. This is a complete reread, not a patch: keep its current extracted value when correct, and use null for a case_name, court, or date that is not stated for this citation. A null explicitly clears an incorrectly extracted value; it never means to keep the old reading. The locator is required and cannot be cleared. To replace or supply a field, copy its source quote exactly from the filing window: case name before the locator, court and date after the colocation group, docket number within its locator. A reporter locator is fixed. For a complete adversarial name, use kind=adversarial with both printed parties joined by "v."; for "In re" or "Ex parte", use its printed subject. A credible lone-party or other incomplete name fragment belonging to this citation remains a filing.case_name reading and takes normalized_case_name with kind=partial and only its partial text. Leave plaintiff, defendant, and subject null for kind=partial. A fragment belonging to a neighboring citation is not this citation's name. Set both filing.case_name and filing.normalized_case_name to null only when no name or fragment is grounded for this citation. Never fill a missing party from the third-party citation. For an inferred court, the inferred reading identifies why the filing may have no printed court label. Keep the provided inferred-court reading when the reporter supports it; absence of a printed label alone is not a reason to clear a valid inference.

Compare the two *printed citations* field by field, separately from treatment. Identical written names may match even when the surrounding discussion says that their citation is fictitious; treatment expresses that negative evidence. Use match for equivalent values, mismatch for real conflicts, unavailable only when one side lacks that field. Consider conventional abbreviations and equivalent docket-number forms, but treat a misspelling as a mismatch rather than an abbreviation. A third-party document's issue date merely identifies when that evidence existed; it is not the date written in its citation. Explain each assessment. Report a field conflict even when other fields match. Use only the supplied texts for case-specific facts.

Then make an independent final identity judgment in identity_verdict. The field comparisons are evidence, not a formula for this judgment. Use correct_identity only when the evidence supports the cited authority and decision without a material unresolved conflict; avoid admitting a false citation because a document merely repeats it. Use wrong_identity when the evidence clearly establishes a materially wrong cited identity or field. A docket can identify one case with multiple orders or opinions on different dates: if the case is corroborated but the particular cited decision or date is not, use partially_corroborated. This is a qualified finding, not a declaration that the full citation is correct. A different date alone does not establish a different case, and a matching docket alone does not prove the specific decision. If you select a grounded citation but cannot form a reliable positive, negative, or qualified opinion, use undetermined and explain the uncertainty. Explain the particular basis and any unresolved conflict in reason; do not treat the surrounding document's publication or filing date as the cited decision date.

Return all required structured fields. If no excerpt contains a reviewable citation at the locator, set source, evidence_index, citation_quote, context_quote, treatment, filing, third_party, comparisons, and identity_verdict to null, and explain why. That is a routing outcome, not an identity opinion."""

_INSTRUCTION = """Source citation kind: {{kind}}
Filing text before locator: {{before}}
Filing text after locator: {{after}}
Current filing readings: {{current}}
Fetched third-party citation excerpts with source and evidence_index: {{evidence}}"""


@dataclass(slots=True)
class MelleaBodyReviewer:
    """Use the shared repair budget, grounding checks, and replay key."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Body review requires positive attempt and token limits")

    async def __call__(self, context: BodyReviewContext) -> BodyCorroborationResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        spec = InstructIvrSpec(
            description=_INSTRUCTION,
            prefix=_PREFIX,
            user_variables={
                "kind": context.root.kind.value,
                "before": context.name_window[0],
                "after": context.following_window[0],
                "current": json.dumps(context.current, ensure_ascii=False),
                "evidence": json.dumps(_prompt_evidence(context), ensure_ascii=False),
            },
        )
        decision, failure, attempts = await run_identity_review(
            self.session,
            spec,
            BodyCorroborationDecision,
            validate=context.validate_decision,
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(BODY_REVIEW, context.root.id),
        )
        return BodyCorroborationResult(decision=decision, failure_reason=failure, attempts=attempts)


def _prompt_evidence(context: BodyReviewContext) -> list[dict[str, object]]:
    # Exclude search pages, document metadata and provider error messages.
    return [
        {
            "source": item.source.value,
            "evidence_index": item.index,
            "body_id": item.excerpt.body_id,
            "issued_on": item.excerpt.issued_on.isoformat() if item.excerpt.issued_on else None,
            "excerpt": item.excerpt.excerpt,
            "anchor_span": asdict(item.excerpt.anchor_span),
        }
        for item in context.evidence
    ]
