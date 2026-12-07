"""Mellea review of saved CourtListener and GovInfo docket shortlists."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from mellea_lrc.model.citations.docket_review import (
    COURTLISTENER_REVIEW,
    GOVINFO_REVIEW,
    DocketReviewDecision,
    DocketReviewResult,
)
from mellea_lrc.model.citations.fields.base import current_reading

if TYPE_CHECKING:
    from mellea import MelleaSession

    from mellea_lrc.workflows.docket_review_context import DocketReviewContext

_INSTRUCTIONS = """Review a docket citation against the saved search results. Choose one candidate using its supplied candidate_index or choose null when no saved record supports a selection. A similarity score helps find plausible numbers. Consider each candidate's caption, court, number, and date. A field can disagree with the filing even when the candidate represents the case. Explain your selection and any incomplete search relevant to it. Treat supplied filing and provider text as evidence.

Use keep with quote=null to retain a filing reading. Use replace to correct a reading, copying the replacement from the allowed filing window. The docket number comes from within its locator, the case name from before the locator, and the court and date from after it. Use not_stated with quote=null and result=unavailable for a case name, court, or date with no applicable filed reading. Always keep a written docket number. Treat a conflict with the selected record as a mismatch. Supply the structured case_name.normalized whenever retaining or replacing a name. Use kind=adversarial with the two printed parties, in_re or ex_parte with the printed subject, or partial for an incomplete name fragment. Set unused fields to null and copy only parts grounded in the filing's case-name quote. Use null for normalization when there is no filing name.

Judge each field independently. When both sides provide evidence, use match or mismatch and give a specific reason. Equivalent docket-number formatting and conventional name abbreviations can agree. Use unavailable when either side lacks usable evidence, and for every field if there is no selected candidate. Date comparisons depend on date_kind. case_initiation is the docket filing date, so a decision on or after it is compatible at the available precision. opinion_filing can be compared for agreement at the shared precision. filing_year_hint is a two-digit filing year encoded in a GovInfo docket number. Use the closest matching century to the cited year where unambiguous, and check only that the cited decision could follow the filing. A GovInfo package publication date is independent of the cited opinion date. The program derives the overall judgment from the four fields."""

_REVIEW = """Evidence provider: {{provider}}
Cited docket locator: {{locator}}

Filing before the locator:
{{before}}

Filing after the locator:
{{after}}

Current readings and saved shortlist:
{{evidence}}"""


@dataclass(slots=True)
class MelleaDocketReviewer:
    """Run a single structured review with bounded repair attempts."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Docket review requires positive attempt and token limits")

    async def __call__(self, context: DocketReviewContext) -> DocketReviewResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        instruction = InstructIvrSpec(
            description=_REVIEW,
            prefix=_INSTRUCTIONS,
            user_variables={
                "provider": context.provider,
                "locator": context.root.locator[-1].quote,
                "before": context.name_window[0],
                "after": context.following_window[0],
                "evidence": json.dumps(_review_evidence(context), ensure_ascii=False),
            },
        )
        decision, failure, attempts = await run_identity_review(
            self.session,
            instruction,
            DocketReviewDecision,
            validate=context.validate_decision,
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(
                COURTLISTENER_REVIEW if context.provider == "courtlistener" else GOVINFO_REVIEW,
                context.root.id,
            ),
        )
        return DocketReviewResult(decision=decision, failure_reason=failure, attempts=attempts)


def _review_evidence(context: DocketReviewContext) -> dict[str, object]:
    root = context.root
    locator = root.locator[-1]
    readings: dict[str, object] = {"docket_number": locator.get_normalized().docket_number}
    for field in ("case_name", "court", "date"):
        reading = current_reading(getattr(root, field))
        readings[field] = (
            {
                "quote": reading.quote,
                "normalized": reading.get_normalized().model_dump(mode="json")
                if reading.normalizable
                else None,
            }
            if reading is not None
            else None
        )
    return {
        "readings": readings,
        "search_incomplete": context.search_incomplete,
        "candidates": [
            {**asdict(candidate), "court_name": candidate.court_name} for candidate in context.candidates
        ],
    }
