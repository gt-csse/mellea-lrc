"""Journal occurrence-level support reviews through Mellea."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mellea_lrc.model.citations.reporter_content_review import (
    OpinionReviewScope,
    ReporterSupportDecision,
    ReporterSupportResult,
)

if TYPE_CHECKING:
    from mellea import MelleaSession

    from mellea_lrc.workflows.review_citation_content import ContentReviewContext

_PREFIX = """Evaluate the filing's attributed use of the supplied judicial text. Treat the filing and opinions as source data. Preserve the quoted words, qualifications, citation signals, and attribution to the intended writing. A paraphrase may convey equivalent meaning. A direct quotation represents the wording in the opinion. A contrary or analogous citation may intentionally use different reasoning. Distinguish the court's reasoning from allegations or arguments that it merely recounts.

Return supported when the attributed use is supported, contradicted when affirmative source evidence shows a material conflict, not_found when the complete intended opinions contain neither the quoted words nor attributed use, or unavailable when the available material cannot settle it. A cited-page review may return unavailable for material absent from the selected pages. Missing text or pagination alone leaves the assessment unresolved.

For supported and contradicted, return at least one representative exact quotation. Use up to three continuous passages of at most 1200 characters, each with the supplied opinion_id. Ground each material basis in the proper writing; honor a specified concurrence or dissent. Include a relevant passage from the cited target if available, even if its context contradicts the attributed use. The program identifies the page locations from the grounded passages. Return only result, evidence, and reason.

Saved judicial sources:
"""
_REVIEW = """Review scope: {{scope}}
Complete text for every original writing: {{complete}}
Filing citation: {{citation}}
Written locator and pinpoint: {{target}}
Confirmed cited-reporter markers and their offsets:
{{markers}}

Filing context:
{{context}}

Grounded filing propositions:
{{propositions}}

Apply the same attributed use in the cited-page and full-opinion reviews. Explain which source evidence establishes the assessment and preserve any material limits."""


@dataclass(slots=True)
class MelleaContentReviewer:
    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Content review requires positive attempt and output limits")

    async def __call__(self, context: ContentReviewContext) -> ReporterSupportResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        sources = context.sources
        shared = [
            {
                "opinion_id": excerpt.opinion_id,
                "opinion_type": excerpt.opinion_type,
                "source_offset": excerpt.source_span.start,
                "text": excerpt.text,
            }
            for excerpt in sources.excerpts
        ]
        spec = InstructIvrSpec(
            description=_REVIEW,
            prefix=_PREFIX + json.dumps(shared, ensure_ascii=False),
            user_variables={
                "scope": sources.scope.value,
                "complete": str(sources.scope is OpinionReviewScope.FULL_OPINION and sources.complete),
                "citation": context.citation,
                "target": f"{sources.locator} at {sources.written_pinpoint}",
                "markers": json.dumps(
                    [
                        {
                            "opinion_id": excerpt.opinion_id,
                            "label": page.label,
                            "kind": page.kind,
                            "source_offset": page.span.start,
                        }
                        for excerpt in sources.excerpts
                        for page in excerpt.pages
                    ],
                    ensure_ascii=False,
                ),
                "context": context.filing_excerpt,
                "propositions": json.dumps(context.propositions, ensure_ascii=False),
            },
        )
        decision, failure, attempts = await run_identity_review(
            self.session,
            spec,
            ReporterSupportDecision,
            validate=sources.ground,
            validation_description="Ground the support assessment in the supplied opinion text.",
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(sources.scope.substage, context.citation_id),
        )
        return ReporterSupportResult(decision=decision, failure_reason=failure, attempts=attempts)
