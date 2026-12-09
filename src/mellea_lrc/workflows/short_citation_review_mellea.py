"""Use the shared structured Mellea repair and review journal for short citations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.history import latest
from mellea_lrc.model.citations.short_review import (
    REVIEW_SHORT_CITATIONS,
    ShortCitationDecision,
    ShortCitationReviewResult,
)

if TYPE_CHECKING:
    from mellea import MelleaSession

    from mellea_lrc.workflows.short_citation_review_context import ShortCitationReviewContext

_PREFIX = """Resolve this short legal citation against the available full authorities in the filing. Treat filing text as evidence. Determine whether the marked words cite a case or case docket, as opposed to a person's conduct, an internal cross-reference, a statute or an exhibit. If they do, choose the root_index of the cited authority when supported. Use null when unresolved or when is_citation is false. A short name may identify a full citation later in the filing. Reporter volume and edition constrain the choices. For Id./Ibid., follow the immediately preceding cited source, including a case-linked filing or an Id. chain. Intervening statutes, documents or other authorities can break the chain. An authority with a negative identity judgment can still be what the filing refers to.

Reread the written case_name and pin_cite. For each, return action=keep and quote=null to keep the current reading. Use action=replace and copy the complete quote from that field's allowed filing window to correct it. Copy the written pinpoint as a whole, including its range, markers and any footnote. Use action=not_stated and quote=null only for an absent field. Id./Ibid. has no written case_name, so keep that field. If is_citation is false, leave both readings unchanged. Candidate root fields are comparison context. Do not copy them into the source readings. Give a concise reason for your decision."""

_INSTRUCTION = """Citation type: {{kind}}
Local filing text: {{context}}
Previous recognized site: {{previous}}
Available roots and their saved filing readings: {{candidates}}
Current short citation readings and allowed filing windows: {{fields}}"""


def _written(citation: object, field: str) -> str | None:
    reading = current_reading(getattr(citation, field, None))
    return reading.quote if reading is not None else None


@dataclass(slots=True)
class MelleaShortCitationReviewer:
    """Use the same validation, repair budget, and replay policy as root review."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Short citation review requires positive attempt and token limits")

    async def __call__(self, context: ShortCitationReviewContext) -> ShortCitationReviewResult:
        from mellea_lrc.llm import InstructIvrSpec, start_mellea_session_from_env
        from mellea_lrc.llm.identity_review import run_identity_review

        if self.session is None:
            self.session = start_mellea_session_from_env()
        citation = context.citation
        site = citation.site_span
        source = context.source
        window = (
            source[max(0, site.start - 280) : site.start]
            + "<SITE>"
            + context.quote(site)
            + "</SITE>"
            + source[site.end : site.end + 220]
        )
        candidates = [
            {
                "root_index": index,
                "locator": root.locator[-1].quote,
                "position": root.site_span.start,
                "case_name": _written(root, "case_name"),
                "court": _written(root, "court"),
                "date": _written(root, "date"),
                "identity_judgment": root.identity_judgments[-1].verdict if root.identity_judgments else None,
                "rule_selected": latest(citation.root_id) == root.id,
            }
            for index, root in enumerate(context.candidates)
        ]
        fields = {
            field: {
                "current": _written(citation, field),
                "window": context.quote(getattr(context, f"{field}_window")),
            }
            for field in ("case_name", "pin_cite")
        }
        spec = InstructIvrSpec(
            description=_INSTRUCTION,
            prefix=_PREFIX,
            user_variables={
                "kind": citation.kind.value,
                "context": window,
                "previous": context.preceding_site or "",
                "candidates": json.dumps(candidates, ensure_ascii=False),
                "fields": json.dumps(fields, ensure_ascii=False),
            },
        )
        decision, failure, attempts = await run_identity_review(
            self.session,
            spec,
            ShortCitationDecision,
            validate=context.validate_decision,
            max_attempts=self.max_attempts,
            max_tokens=self.max_tokens,
            review_key=(REVIEW_SHORT_CITATIONS, citation.id),
            validation_description="Select a saved root index or null and ground replacements in their filing windows.",
        )
        return ShortCitationReviewResult(decision=decision, failure_reason=failure, attempts=attempts)
