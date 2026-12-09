"""Durable start and resume for one native validation run."""

# Checkpoints and process ownership must be committed before execution advances.
# ruff: noqa: ASYNC240
from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from mellea_lrc.api import read_native_document, validate_native_document
from mellea_lrc.extraction.field_readers.ml_cite.models import MLReaderConfig
from mellea_lrc.llm.journal import ReviewJournal
from mellea_lrc.model.citations.reporter_content_review import JUDGE_CITATION_CONTENT
from mellea_lrc.model.citations.short_review import REVIEW_SHORT_CITATIONS
from mellea_lrc.model.document import Document
from mellea_lrc.model.preprocessed_document import PreprocessedDocument
from mellea_lrc.run_checkpoint import RunError, own_run, sync_directory, write_checkpoint
from mellea_lrc.run_provider_failures import checkpoint_interruption, provider_retry_after

_ROUTING_ENV = (
    "COURTLISTENER_BASE_URL",
    "GOVINFO_BASE_URL",
    "GOVINFO_TIMEOUT_SECONDS",
    "MELLEA_LRC_LLM_API_BASE",
    "MELLEA_LRC_LLM_MODEL",
    "MELLEA_LRC_LLM_TEMPERATURE",
)
_DEPENDENCIES = (
    "courts-db",
    "docling",
    "eyecite",
    "mellea",
    "openai",
    "pydantic",
    "pypdf",
    "rapidfuzz",
    "reporters-db",
    "requests",
    "torch",
    "transformers",
)


class NativeRunOptions(BaseModel):
    """Options fixed when a native run starts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    include_content: bool = True
    retrospective_date: date | None = None
    ml_cite: MLReaderConfig | None = None

    @property
    def final_substage(self) -> str:
        return JUDGE_CITATION_CONTENT if self.include_content else REVIEW_SHORT_CITATIONS


class _RunRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    output: Path
    input: PreprocessedDocument
    source_sha256: str | None
    options: NativeRunOptions
    settings_sha256: str
    implementation_sha256: str
    status: Literal["ready", "running", "interrupted", "complete"] = "ready"
    updated_at: datetime
    error: str | None = None
    retry_not_before: datetime | None = None
    completed_sha256: str | None = None


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _settings_sha() -> str:
    # Store no provider credential or endpoint string in run metadata.
    return _digest({name: os.getenv(name) for name in _ROUTING_ENV})


def _implementation_sha() -> str:
    package = Path(__file__).parent
    dependencies = {}
    for name in _DEPENDENCIES:
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return _digest(
        {
            "source": {str(path.relative_to(package)): _sha(path) for path in sorted(package.rglob("*.py"))},
            "dependencies": dependencies,
        }
    )


def _document_input(document: Document) -> PreprocessedDocument:
    return PreprocessedDocument.model_validate(
        document.model_dump(mode="python", include=set(PreprocessedDocument.model_fields))
    )


def _encode(model: BaseModel) -> bytes:
    return (model.model_dump_json(indent=2) + "\n").encode()


def _paths(output: Path) -> tuple[Path, Path]:
    output = output.expanduser()
    output = output.parent.resolve() / output.name
    directory = output.with_name(output.name + ".run")
    if output.is_symlink() or directory.is_symlink():
        raise RunError("Native run output and its .run directory must not be symlinks")
    return output, directory


def _record_update(path: Path, record: _RunRecord, **updates: object) -> _RunRecord:
    record = record.model_copy(update={"updated_at": datetime.now(UTC), **updates})
    write_checkpoint(path, _encode(record))
    return record


async def _execute(document: Document, directory: Path, record: _RunRecord) -> Document:
    ledger, saved = directory / "run.json", directory / "checkpoint.json"
    record = _record_update(ledger, record, status="running", error=None, retry_not_before=None)
    previous = document if saved.is_file() else None

    def save(checkpoint: Document) -> None:
        nonlocal previous
        if checkpoint is previous:
            return
        if _document_input(checkpoint) != record.input:
            raise RunError("Native workflow changed the saved document input")
        payload = _encode(checkpoint)
        if interrupted := checkpoint_interruption(checkpoint):
            failures = directory / "failed-checkpoints"
            failures.mkdir(exist_ok=True, mode=0o700)
            sync_directory(directory)
            write_checkpoint(failures / (hashlib.sha256(payload).hexdigest() + ".json"), payload)
            raise interrupted
        write_checkpoint(saved, payload)
        previous = checkpoint

    try:
        fingerprint = _digest(
            {
                "input": record.input.model_dump(mode="json"),
                "options": record.options.model_dump(mode="json"),
                "settings": record.settings_sha256,
                "implementation": record.implementation_sha256,
            }
        )
        with ReviewJournal(directory / "reviews", run_fingerprint=fingerprint):
            document = await validate_native_document(
                document,
                include_content=record.options.include_content,
                retrospective_date=record.options.retrospective_date,
                ml_cite=record.options.ml_cite,
                checkpoint=save,
            )
        if record.options.final_substage not in document.substage_runs:
            raise RunError("Native validation did not reach its required final stage")
        save(document)
        payload = saved.read_bytes()
        if record.output.exists():
            if record.output.read_bytes() != payload:
                raise RunError(
                    f"Output already exists and differs from the native checkpoint: {record.output}"
                )
        else:
            write_checkpoint(record.output, payload, replace=False)
        _record_update(
            ledger,
            record,
            status="complete",
            completed_sha256=hashlib.sha256(payload).hexdigest(),
        )
    except BaseException as error:
        delay = provider_retry_after(error)
        retry_at = None
        if delay:
            now = datetime.now(UTC)
            limit = datetime.max.replace(tzinfo=UTC)
            retry_at = limit if delay >= (limit - now).total_seconds() else now + timedelta(seconds=delay)
        _record_update(
            ledger,
            record,
            status="interrupted",
            error=type(error).__name__,
            retry_not_before=retry_at,
        )
        if not isinstance(error, Exception):
            raise
        detail = str(error) if isinstance(error, RunError) else type(error).__name__
        timing = f" after {retry_at.isoformat()}" if retry_at is not None else ""
        raise RunError(
            f"Native validation interrupted ({detail}). Resume{timing}: {record.output}"
        ) from error
    return document


async def validate(source: Path | str, output: Path, *, options: NativeRunOptions | None = None) -> Document:
    """Start one native run and publish its Document only after successful validation."""
    output, directory = _paths(output)
    if output.exists():
        raise RunError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir(exist_ok=True, mode=0o700)
    sync_directory(output.parent)
    with own_run(directory):
        if output.exists() or any(
            item.name != "owner.lock" and not item.name.startswith(".run.json-")
            for item in directory.iterdir()
        ):
            raise RunError(f"Native run already exists. Use resume: {output}")
        if isinstance(source, Path):
            source = source.expanduser().resolve()
        source_sha = _sha(source) if isinstance(source, Path) else None
        document = read_native_document(source)
        if isinstance(source, Path) and _sha(source) != source_sha:
            raise RunError("Original source changed during preprocessing")
        record = _RunRecord(
            output=output,
            input=_document_input(document),
            source_sha256=source_sha,
            options=options or NativeRunOptions(),
            settings_sha256=_settings_sha(),
            implementation_sha256=_implementation_sha(),
            updated_at=datetime.now(UTC),
        )
        write_checkpoint(directory / "run.json", _encode(record))
        return await _execute(document, directory, record)


async def resume(output: Path) -> Document:
    """Continue a native run starting from its last intact substage."""
    output, directory = _paths(output)
    ledger, saved = directory / "run.json", directory / "checkpoint.json"
    if not ledger.is_file():
        raise RunError(f"No saved native run for {output}")
    with own_run(directory):
        record = _RunRecord.model_validate_json(ledger.read_bytes())
        if record.output != output:
            raise RunError("Run metadata belongs to another output path")
        if record.status == "complete":
            if not output.is_file() or _sha(output) != record.completed_sha256:
                raise RunError("Completed native output changed or is missing")
            return Document.model_validate_json(output.read_bytes())
        if record.retry_not_before is not None and record.retry_not_before > datetime.now(UTC):
            raise RunError(f"Provider cooldown remains active until {record.retry_not_before.isoformat()}")
        if record.source_sha256 is not None:
            source = Path(record.input.source_path or "")
            if not source.is_file() or _sha(source) != record.source_sha256:
                raise RunError("Original source changed or is unavailable")
        if _settings_sha() != record.settings_sha256 or _implementation_sha() != record.implementation_sha256:
            raise RunError("Restore the original routing settings and implementation before resuming")
        document = (
            Document.model_validate_json(saved.read_bytes())
            if saved.is_file()
            else Document.from_preprocessed(record.input)
        )
        if _document_input(document) != record.input:
            raise RunError("Saved document input changed")
        if output.exists() and (
            record.options.final_substage not in document.substage_runs or _sha(output) != _sha(saved)
        ):
            raise RunError(f"Unrelated output already exists: {output}")
        return await _execute(document, directory, record)
