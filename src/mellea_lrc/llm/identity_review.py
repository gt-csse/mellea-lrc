"""Run structured citation review through Mellea's repair loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar

from mellea.core import ValidationResult
from mellea.stdlib.requirements import req
from mellea.stdlib.sampling import MultiTurnStrategy
from pydantic import BaseModel, ValidationError

from mellea_lrc.model.citations.review import ReviewAttempt

if TYPE_CHECKING:
    from mellea import MelleaSession
    from mellea.core import Context

    from mellea_lrc.llm import InstructIvrSpec

_Decision = TypeVar("_Decision", bound=BaseModel)


def _parse_response(value: object, decision_type: type[_Decision]) -> _Decision:
    if isinstance(value, str | bytes | bytearray):
        return decision_type.model_validate_json(value)
    return decision_type.model_validate(value)


def _feedback(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        first = error.errors(include_input=False, include_url=False)[0]
        field = ".".join(str(part) for part in first["loc"])
        return f"{field}: {first['msg']}" if field else first["msg"]
    return str(error)


async def run_identity_review(
    session: MelleaSession,
    spec: InstructIvrSpec,
    decision_type: type[_Decision],
    *,
    validate: Callable[[_Decision], object],
    max_attempts: int,
    max_tokens: int,
) -> tuple[_Decision | None, str | None, tuple[ReviewAttempt, ...]]:
    """Validate each generated answer and save outputs plus repair feedback."""

    from mellea_lrc.llm import run_instruct_ivr

    def check(ctx: Context) -> ValidationResult:
        output = ctx.last_output()
        if output is None:
            return ValidationResult(result=False, reason="Return one JSON object matching the review schema")
        try:
            validate(_parse_response(output.value, decision_type))
        except ValueError as exc:
            return ValidationResult(result=False, reason=_feedback(exc))
        return ValidationResult(result=True)

    instruction = replace(
        spec,
        output_format=decision_type,
        requirements=(
            *spec.requirements,
            req(
                "Return valid JSON with evidence-grounded comparisons and filing corrections.",
                validation_fn=check,
            ),
        ),
    )
    sampling = await run_instruct_ivr(
        session,
        instruction,
        strategy=MultiTurnStrategy(loop_budget=max_attempts),
        model_options={"temperature": 0, "max_tokens": max_tokens},
    )
    attempts = tuple(
        ReviewAttempt(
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
        reason = "\n".join(attempts[sampling.result_index].failures) or "Model review exhausted its attempts"
        return None, reason, attempts
    try:
        decision = _parse_response(sampling.result.value, decision_type)
        validate(decision)
    except ValueError as exc:
        return None, _feedback(exc), attempts
    return decision, None, attempts
