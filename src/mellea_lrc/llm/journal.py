"""Persist completed model reviews beside a resumable run."""

from __future__ import annotations

import hashlib
import json
import os
from contextvars import ContextVar, Token
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import TYPE_CHECKING, Literal, Self
from urllib.parse import quote, quote_plus

from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from mellea_lrc.model.citations.review import ReviewAttempt

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from types import TracebackType

_ACTIVE: ContextVar[ReviewJournal | None] = ContextVar("mellea_lrc_review_journal", default=None)


def active_journal() -> ReviewJournal | None:
    """Return the journal owned by the current run, when enabled."""
    return _ACTIVE.get()


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


class SavedReview(BaseModel):
    """The response or exhausted repair result accepted by the review adapter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: dict[str, JsonValue] | None
    failure_reason: str | None
    attempts: tuple[ReviewAttempt, ...]

    @model_validator(mode="after")
    def _validate_result(self) -> Self:
        if (self.decision is None) == (self.failure_reason is None):
            raise ValueError("A saved review requires one decision or failure")
        return self


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    request_sha256: str
    result_sha256: str
    result: SavedReview


def _write_once(destination: Path, value: object) -> None:
    """Flush a complete entry before publishing its final filename."""
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=".review-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # A concurrent writer cannot replace a completed entry.
        os.link(temporary, destination)
        if os.name == "posix":
            descriptor = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _check_credentials(value: object, credentials: tuple[str, ...]) -> None:
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False)
    for credential in set(credentials):
        for spelling in {credential, quote(credential, safe=""), quote_plus(credential, safe="")}:
            if spelling and json.dumps(spelling, ensure_ascii=False)[1:-1] in serialized:
                raise ValueError("Model review contains provider credentials and cannot be journaled")


class ReviewJournal:
    """Reuse completed reviews when the same run resumes an interrupted stage.

    The caller owns the run directory and supplies a stable fingerprint of the
    source and execution configuration. A run may have only one process owner.
    """

    def __init__(self, directory: Path, *, run_fingerprint: str) -> None:
        if not run_fingerprint:
            raise ValueError("A review journal requires a run fingerprint")
        self.directory = Path(directory)
        self._run_sha256 = _digest(run_fingerprint)
        self._token: Token[ReviewJournal | None] | None = None
        self._lock = Lock()
        self._in_flight: set[str] = set()

    def __enter__(self) -> Self:
        if active_journal() is not None or self._token is not None:
            raise RuntimeError("A review journal is already active")
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        binding = self.directory / "run.json"
        expected = {"version": 1, "run_sha256": self._run_sha256}
        if not binding.exists():
            try:
                _write_once(binding, expected)
            except FileExistsError:
                pass
        if json.loads(binding.read_text(encoding="utf-8")) != expected:
            raise ValueError("The review journal belongs to a different run")
        self._token = _ACTIVE.set(self)
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._token is None:
            raise RuntimeError("The review journal is inactive")
        _ACTIVE.reset(self._token)
        self._token = None

    async def resolve(
        self,
        *,
        substage: str,
        citation_id: str,
        request: object,
        invoke: Callable[[], Awaitable[SavedReview]],
        credentials: tuple[str, ...] = (),
    ) -> SavedReview:
        """Read a completed outcome or record this review before returning it."""
        if active_journal() is not self:
            raise RuntimeError("The review journal is inactive")
        key = _digest((substage, citation_id))
        request_sha256 = _digest(request)
        destination = self.directory / f"{key}.json"
        with self._lock:
            if key in self._in_flight:
                raise RuntimeError("This citation review is already running")
            self._in_flight.add(key)
        try:
            saved = self._read(destination, request_sha256, credentials)
            if saved is not None:
                return saved
            saved = await invoke()
            payload = saved.model_dump(mode="json")
            _check_credentials(payload, credentials)
            _write_once(
                destination,
                _Entry(
                    request_sha256=request_sha256,
                    result_sha256=_digest(payload),
                    result=saved,
                ).model_dump(mode="json"),
            )
            return saved
        finally:
            with self._lock:
                self._in_flight.remove(key)

    @staticmethod
    def _read(destination: Path, request_sha256: str, credentials: tuple[str, ...]) -> SavedReview | None:
        try:
            encoded = destination.read_bytes()
        except FileNotFoundError:
            return None
        entry = _Entry.model_validate_json(encoded)
        if entry.request_sha256 != request_sha256:
            raise ValueError("Saved model review inputs changed. Start a new run to change them.")
        payload = entry.result.model_dump(mode="json")
        if entry.result_sha256 != _digest(payload):
            raise ValueError("Saved model review result changed")
        _check_credentials(payload, credentials)
        return entry.result
