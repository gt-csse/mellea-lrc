"""Run structured citation review through Mellea's repair loop."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar

from mellea.core import ValidationResult
from mellea.stdlib.requirements import req
from mellea.stdlib.sampling import MultiTurnStrategy
from pydantic import BaseModel, ValidationError

from mellea_lrc.core.json import serialize_value
from mellea_lrc.llm.config import LLM_API_KEY_ENV
from mellea_lrc.llm.journal import SavedReview, active_journal
from mellea_lrc.model.citations.review import ReviewAttempt

if TYPE_CHECKING:
    from mellea import MelleaSession
    from mellea.core import Context

    from mellea_lrc.llm import InstructIvrSpec

_Decision = TypeVar("_Decision", bound=BaseModel)
_DEFAULT_VALIDATION = "Return valid JSON with evidence-grounded comparisons and filing corrections."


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
    review_key: tuple[str, str] | None = None,
    validation_description: str = _DEFAULT_VALIDATION,
) -> tuple[_Decision | None, str | None, tuple[ReviewAttempt, ...]]:
    """Validate each generated answer and save outputs plus repair feedback."""
    journal = active_journal()
    if journal is None:
        return await _run_identity_review(
            session,
            spec,
            decision_type,
            validate=validate,
            max_attempts=max_attempts,
            max_tokens=max_tokens,
            validation_description=validation_description,
        )
    if review_key is None:
        raise ValueError("A journaled review requires a substage and citation ID")

    async def invoke() -> SavedReview:
        decision, failure, attempts = await _run_identity_review(
            session,
            spec,
            decision_type,
            validate=validate,
            max_attempts=max_attempts,
            max_tokens=max_tokens,
            validation_description=validation_description,
        )
        return SavedReview(
            decision=decision.model_dump(mode="json") if decision is not None else None,
            failure_reason=failure,
            attempts=attempts,
        )

    requirements = [requirement.description for requirement in spec.requirements]
    if validation_description != _DEFAULT_VALIDATION:
        requirements.append(validation_description)
    backend = getattr(session, "backend", None)
    client = getattr(backend, "_client", None)
    saved = await journal.resolve(
        substage=review_key[0],
        citation_id=review_key[1],
        request={
            "backend": f"{type(backend).__module__}.{type(backend).__qualname__}",
            "model": str(getattr(backend, "model_id", "")),
            "endpoint": str(getattr(client, "base_url", None) or getattr(backend, "_base_url", "")),
            "backend_options": serialize_value(getattr(backend, "model_options", {})),
            "description": spec.description,
            "prefix": spec.prefix,
            "grounding": dict(spec.grounding_context),
            "variables": dict(spec.user_variables),
            "requirements": requirements,
            "schema": decision_type.model_json_schema(),
            "max_attempts": max_attempts,
            "max_tokens": max_tokens,
        },
        invoke=invoke,
        credentials=tuple(
            credential
            for credential in (
                getattr(backend, "_api_key", None),
                getattr(client, "api_key", None),
                os.getenv(LLM_API_KEY_ENV),
                os.getenv("OPENAI_API_KEY"),
            )
            if isinstance(credential, str) and credential
        ),
    )
    if saved.decision is None:
        return None, saved.failure_reason, saved.attempts
    decision = decision_type.model_validate(saved.decision)
    validate(decision)
    return decision, None, saved.attempts


async def _run_identity_review(
    session: MelleaSession,
    spec: InstructIvrSpec,
    decision_type: type[_Decision],
    *,
    validate: Callable[[_Decision], object],
    max_attempts: int,
    max_tokens: int,
    validation_description: str,
) -> tuple[_Decision | None, str | None, tuple[ReviewAttempt, ...]]:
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
                validation_description,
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
