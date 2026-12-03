"""Mellea's model reviewer for saved exact reporter evidence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from pydantic import ValidationError

from mellea_lrc.model.citations.fields.base import current_reading
from mellea_lrc.model.citations.fields.court import Court
from mellea_lrc.model.citations.reporter_review import (
    ReporterReviewAttempt,
    ReporterReviewDecision,
    ReporterReviewResult,
)
from mellea_lrc.workflows.judge_reporter_roots_rule import reporter_locator_compatible
from mellea_lrc.workflows.retrieve_reporter_root_evidence import candidate_court_id

if TYPE_CHECKING:
    from mellea import MelleaSession
    from mellea.core import Context, ValidationResult

    from mellea_lrc.workflows.review_reporter_roots import ReporterReviewContext

_INSTRUCTIONS = """Review a reporter citation using the following filing text and saved lookup evidence.
Choose candidate 0 when only one is supplied. For multiple candidates choose one representative, or return null when no record can be selected. Consider all records, including those that failed rules. Explain your selection. The reporter locator is fixed.

For each field, use action=keep with quote=null to keep an existing reading. Use replace when the filing supplies a better reading and copy its exact text. Quote the case name before the locator and court and date after it. Use not_stated with quote=null and result=unavailable for a field the filing does not supply. Keep an inferred court if the reporter supports that inference. Treat disagreement with a retrieved record as a mismatch.

Supply the structured case_name.normalized whenever keeping or replacing a written name. Use kind=adversarial with the two written parties, in_re or ex_parte with the written subject, or partial with only the incomplete fragment. Set unused fields to null. Copy the supported parts from the filing's case-name quote, collapsing whitespace as needed. Use a null normalization when there is no filing reading.

Judge each reading against the chosen record. Use match or mismatch with a specific reason when both sides have evidence. Normal legal abbreviations can be equivalent. Compare dates at their shared precision. The opinion and its linked docket are distinct sources of court evidence. If you select null or either side lacks a reading, use unavailable for that comparison. Use the supplied evidence for case-specific facts. Return the selection and field reviews; the program derives the overall identity judgment."""

_REVIEW = """Reporter locator: {{locator}}

Filing before the locator:
{{before}}

Filing after the locator:
{{after}}

Current readings and saved candidate evidence:
{{evidence}}"""


@dataclass(slots=True)
class MelleaReporterReviewer:
    """Run a structured review with executable filing and evidence requirements."""

    session: MelleaSession | None = None
    max_attempts: int = 3
    max_tokens: int = 8000

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_tokens < 1:
            raise ValueError("Reporter review requires positive attempt and token limits")

    async def __call__(self, context: ReporterReviewContext) -> ReporterReviewResult:
        from mellea.stdlib.requirements import req
        from mellea.stdlib.sampling import MultiTurnStrategy

        from mellea_lrc.llm import InstructIvrSpec, run_instruct_ivr, start_mellea_session_from_env

        if self.session is None:
            self.session = start_mellea_session_from_env()
        spec = InstructIvrSpec(
            description=_REVIEW,
            prefix=_INSTRUCTIONS,
            user_variables={
                "locator": context.root.locator[-1].quote,
                "before": context.name_window[0],
                "after": context.following_window[0],
                "evidence": json.dumps(_review_evidence(context), ensure_ascii=False),
            },
            output_format=ReporterReviewDecision,
            requirements=(
                req(
                    "Return valid JSON with evidence-grounded reporter judgments and filing corrections.",
                    validation_fn=lambda ctx: _validate_review(ctx, context),
                ),
            ),
        )
        sampling = await run_instruct_ivr(
            self.session,
            spec,
            strategy=MultiTurnStrategy(loop_budget=self.max_attempts),
            model_options={"temperature": 0, "max_tokens": self.max_tokens},
        )
        attempts = tuple(
            ReporterReviewAttempt(
                output=str(generation.value),
                failures=tuple(
                    str(result.reason or "Requirement failed")
                    for _, result in validations
                    if not result.as_bool()
                ),
            )
            for generation, validations in zip(
                sampling.sample_generations, sampling.sample_validations, strict=True
            )
        )
        if not sampling.success:
            reason = (
                "\n".join(attempts[sampling.result_index].failures)
                or "Reporter review exhausted its attempts"
            )
            return ReporterReviewResult(failure_reason=reason, attempts=attempts)
        try:
            decision = _parse_response(sampling.result.value)
            context.validate_decision(decision)
        except ValueError as exc:
            return ReporterReviewResult(failure_reason=_feedback(exc), attempts=attempts)
        return ReporterReviewResult(decision=decision, attempts=attempts)


def _review_evidence(context: ReporterReviewContext) -> dict[str, object]:
    root = context.root
    readings: dict[str, object] = {}
    for field in ("case_name", "court", "date"):
        reading = current_reading(getattr(root, field))
        if reading is None:
            readings[field] = None
            continue
        readings[field] = {
            "quote": reading.quote,
            "normalized": reading.get_normalized().model_dump(mode="json") if reading.normalizable else None,
            "inferred_from_reporter": field == "court" and reading.quote is None,
        }
    query = root.reporter_exact_lookup.query if root.reporter_exact_lookup is not None else None
    candidates = []
    for index, entry in enumerate(context.candidates):
        cluster = entry.cluster
        docket = entry.docket
        opinion_court = candidate_court_id(cluster.court_id, cluster.court)
        docket_court = candidate_court_id(docket.court_id) if docket is not None else None
        candidates.append(
            {
                "candidate_index": index,
                "opinion": asdict(cluster),
                "linked_docket": asdict(docket) if docket is not None else None,
                "opinion_court_name": Court.from_id(opinion_court).name if opinion_court else None,
                "linked_docket_court_name": Court.from_id(docket_court).name if docket_court else None,
                "compatible_listed_locator": reporter_locator_compatible(cluster, query)
                if query is not None
                else None,
                "rule_results": {
                    "case_name": entry.case_name_result,
                    "court": entry.court_result,
                    "date": entry.date_result,
                },
                "passed_rules": entry.passed_rules,
            }
        )
    return {"readings": readings, "candidates": candidates}


def _parse_response(value: object) -> ReporterReviewDecision:
    if isinstance(value, str | bytes | bytearray):
        return ReporterReviewDecision.model_validate_json(value)
    return ReporterReviewDecision.model_validate(value)


def _feedback(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        first = error.errors(include_input=False, include_url=False)[0]
        field = ".".join(str(part) for part in first["loc"])
        return f"{field}: {first['msg']}" if field else first["msg"]
    return str(error)


def _validate_review(ctx: Context, context: ReporterReviewContext) -> ValidationResult:
    from mellea.core import ValidationResult

    output = ctx.last_output()
    if output is None:
        return ValidationResult(
            result=False, reason="Return one JSON object matching the reporter review schema"
        )
    try:
        context.validate_decision(_parse_response(output.value))
    except ValueError as exc:
        return ValidationResult(result=False, reason=_feedback(exc))
    return ValidationResult(result=True)
