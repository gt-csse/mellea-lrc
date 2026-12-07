"""Direct GovInfo package search with source-preserving diagnostics."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qs, quote, quote_plus, urlsplit

import requests

from mellea_lrc.core.http import retry_after_seconds as _retry_after

DEFAULT_BASE_URL = "https://api.govinfo.gov/"
DEFAULT_TIMEOUT_SECONDS = 45.0
_USER_AGENT = "mellea-lrc (+https://github.com/gt-csse/mellea-lrc)"
_RESOURCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*", re.ASCII)
_MAX_PDF_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class GovInfoConfig:
    """GovInfo credentials, service location, and timeout."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        try:
            url = urlsplit(self.base_url)
            valid_url = (
                url.scheme in {"http", "https"}
                and bool(url.hostname)
                and url.username is None
                and url.password is None
                and not url.query
                and not url.fragment
                and not any(character.isspace() for character in self.base_url)
            )
            url.port
        except (TypeError, ValueError):
            valid_url = False
        if not valid_url:
            raise ValueError(
                "GOVINFO_BASE_URL must be an HTTP(S) base URL without credentials, query, or fragment"
            )
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("GOVINFO_API_KEY must be set for GovInfo search")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, int | float)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("GOVINFO_TIMEOUT_SECONDS must be a positive finite number")

    @classmethod
    def from_env(cls) -> GovInfoConfig:
        try:
            timeout = float(os.getenv("GOVINFO_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
        except ValueError:
            raise ValueError("GOVINFO_TIMEOUT_SECONDS must be a positive finite number") from None
        return cls(
            api_key=os.getenv("GOVINFO_API_KEY", "").strip(),
            base_url=os.getenv("GOVINFO_BASE_URL", DEFAULT_BASE_URL),
            timeout_seconds=timeout,
        )


class GovInfoError(RuntimeError):
    """A request or response failure with sanitized diagnostic metadata."""

    def __init__(
        self,
        message: str,
        *,
        failure_type: str,
        upstream_status_code: int | None = None,
        url: str | None = None,
        upstream_detail: Any = None,
        retry_after_seconds: float | None = None,
        api_key: str = "",
    ) -> None:
        super().__init__(_redact(message, api_key))
        self.failure_type = failure_type
        self.upstream_status_code = upstream_status_code
        self.url = _redact(url, api_key)
        self.upstream_detail = _redact(upstream_detail, api_key)
        self.retry_after_seconds = retry_after_seconds


@dataclass(frozen=True, slots=True)
class GovInfoSearchPage:
    """One sanitized response page and its package search results."""

    raw_json: dict[str, Any]
    results: tuple[dict[str, Any], ...]
    count: int
    next_offset_mark: str | None


@dataclass(frozen=True, slots=True)
class GovInfoGranulesPage:
    """One sanitized page of individually retrievable GovInfo granules."""

    raw_json: dict[str, Any]
    granules: tuple[dict[str, Any], ...]
    count: int
    next_offset_mark: str | None


class GovInfoClient:
    """Search GovInfo packages with opaque offset marks."""

    def __init__(self, config: GovInfoConfig | None = None, *, session: requests.Session | None = None):
        self.config = config if config is not None else GovInfoConfig.from_env()
        self.session = session if session is not None else requests.Session()
        self._owns_session = session is None

    def search(
        self,
        query: str,
        *,
        offset_mark: str = "*",
        page_size: int = 100,
        result_level: Literal["package", "default"] = "package",
    ) -> GovInfoSearchPage:
        """Run one package-level POST search and keep the original result envelope."""
        if not query.strip() or not offset_mark or type(page_size) is not int or not 1 <= page_size <= 100:
            raise ValueError("GovInfo search needs a query, an offset mark, and a page size from 1 to 100")
        if result_level not in {"package", "default"}:
            raise ValueError("GovInfo result level must be package or default")
        api_key = self.config.api_key
        url = self.config.base_url.rstrip("/") + "/search"
        try:
            response = self.session.post(
                url,
                params={"api_key": api_key},
                json={
                    "query": query,
                    "pageSize": page_size,
                    "offsetMark": offset_mark,
                    "resultLevel": result_level,
                    "sorts": [{"field": "score", "sortOrder": "DESC"}],
                },
                headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
                timeout=self.config.timeout_seconds,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise GovInfoError(
                "GovInfo search failed before a response was received",
                failure_type="transport_error",
                url=url,
                upstream_detail=str(exc),
                api_key=api_key,
            ) from None
        response_url = response.url or url
        if response.status_code >= 300:
            raise GovInfoError(
                f"GovInfo search returned HTTP {response.status_code}",
                failure_type="http_error",
                upstream_status_code=response.status_code,
                url=response_url,
                upstream_detail=_response_detail(response),
                retry_after_seconds=_retry_after(response.headers.get("Retry-After")),
                api_key=api_key,
            )
        try:
            payload = response.json()
        except ValueError:
            raise GovInfoError(
                "GovInfo search returned invalid JSON",
                failure_type="invalid_json",
                upstream_status_code=response.status_code,
                url=response_url,
                upstream_detail=response.text[:1000],
                api_key=api_key,
            ) from None
        results = payload.get("results") if isinstance(payload, dict) else None
        count = payload.get("count") if isinstance(payload, dict) else None
        if (
            not isinstance(results, list)
            or any(not isinstance(result, dict) for result in results)
            or type(count) is not int
            or count < 0
        ):
            raise GovInfoError(
                "GovInfo search returned an invalid page",
                failure_type="invalid_payload",
                upstream_status_code=response.status_code,
                url=response_url,
                upstream_detail=payload,
                api_key=api_key,
            )

        raw = _redact(payload, api_key)
        mark = payload.get("offsetMark")
        # A marker containing the credential cannot enter checkpoints or subsequent requests.
        next_mark = mark if isinstance(mark, str) and mark and mark == raw.get("offsetMark") else None
        return GovInfoSearchPage(raw, tuple(raw["results"]), count, next_mark)

    def list_granules(
        self, package_id: str, *, offset_mark: str = "*", page_size: int = 100
    ) -> GovInfoGranulesPage:
        """List a package's granules using the configured GovInfo origin."""
        package = _path_id(package_id)
        if not offset_mark or type(page_size) is not int or not 1 <= page_size <= 100:
            raise ValueError("Granule listing needs an offset mark and page size from 1 to 100")
        path = f"packages/{package}/granules"
        raw = self._get_json(path, params={"offsetMark": offset_mark, "pageSize": page_size})
        granules, count = raw.get("granules"), raw.get("count")
        if (
            not isinstance(granules, list)
            or any(not isinstance(item, dict) for item in granules)
            or type(count) is not int
            or count < 0
        ):
            raise GovInfoError("GovInfo returned an invalid granule page", failure_type="invalid_payload")
        next_page = raw.get("nextPage")
        mark = None
        if next_page is not None:
            values = (
                parse_qs(urlsplit(next_page).query).get("offsetMark", [])
                if isinstance(next_page, str)
                else []
            )
            if len(values) != 1 or not values[0] or "[redacted]" in values[0]:
                raise GovInfoError(
                    "GovInfo returned an invalid granule offset mark", failure_type="invalid_pagination"
                )
            mark = values[0]
        return GovInfoGranulesPage(raw, tuple(granules), count, mark)

    def get_granule_summary(self, package_id: str, granule_id: str) -> dict[str, Any]:
        """Fetch one granule summary before downloading any body text."""
        path = _granule_path(package_id, granule_id)
        raw = self._get_json(f"{path}/summary")
        if raw.get("packageId") != package_id or raw.get("granuleId") != granule_id:
            raise GovInfoError("GovInfo returned a different granule summary", failure_type="invalid_payload")
        return raw

    def download_granule_pdf(self, package_id: str, granule_id: str) -> bytes:
        """Download one bounded PDF using validated package and granule identifiers."""
        path = _granule_path(package_id, granule_id)
        with self._get(f"{path}/pdf", accept="application/pdf", stream=True) as response:
            body = bytearray()
            try:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if len(body) + len(chunk) > _MAX_PDF_BYTES:
                        raise GovInfoError(
                            "GovInfo granule exceeds the PDF size limit", failure_type="pdf_size_limit"
                        )
                    body.extend(chunk)
            except requests.RequestException as exc:
                raise GovInfoError(
                    "GovInfo PDF download was interrupted",
                    failure_type="transport_error",
                    upstream_detail=str(exc),
                    api_key=self.config.api_key,
                ) from None
        return bytes(body)

    def _get_json(self, path: str, *, params: dict[str, str | int] | None = None) -> dict[str, Any]:
        with self._get(path, params=params) as response:
            try:
                payload = response.json()
            except ValueError:
                raise GovInfoError(
                    "GovInfo returned invalid JSON",
                    failure_type="invalid_json",
                    url=response.url,
                    api_key=self.config.api_key,
                ) from None
        if not isinstance(payload, dict):
            raise GovInfoError("GovInfo returned a non-object response", failure_type="invalid_payload")
        return _redact(payload, self.config.api_key)

    def _get(
        self,
        path: str,
        *,
        params: dict[str, str | int] | None = None,
        accept: str = "application/json",
        stream: bool = False,
    ) -> requests.Response:
        key = self.config.api_key
        url = f"{self.config.base_url.rstrip('/')}/{path}"
        try:
            response = self.session.get(
                url,
                params={**(params or {}), "api_key": key},
                headers={"Accept": accept, "User-Agent": _USER_AGENT},
                timeout=self.config.timeout_seconds,
                allow_redirects=False,
                stream=stream,
            )
        except requests.RequestException as exc:
            raise GovInfoError(
                "GovInfo request failed before a response was received",
                failure_type="transport_error",
                url=url,
                upstream_detail=str(exc),
                api_key=key,
            ) from None
        if response.status_code >= 300:
            error = GovInfoError(
                f"GovInfo request returned HTTP {response.status_code}",
                failure_type="http_error",
                upstream_status_code=response.status_code,
                url=response.url or url,
                upstream_detail=None if stream else _response_detail(response),
                retry_after_seconds=_retry_after(response.headers.get("Retry-After")),
                api_key=key,
            )
            response.close()
            raise error
        return response

    def close(self) -> None:
        """Close the HTTP session created by this client."""
        if self._owns_session:
            self.session.close()


def _path_id(value: str) -> str:
    if not _RESOURCE_ID.fullmatch(value):
        raise ValueError("GovInfo resource identifier has an invalid path character")
    return value


def _granule_path(package_id: str, granule_id: str) -> str:
    return f"packages/{_path_id(package_id)}/granules/{_path_id(granule_id)}"


def _redact(value: Any, key: str) -> Any:
    if not key:
        return value
    if isinstance(value, str):
        for spelling in {key, quote(key, safe=""), quote_plus(key, safe="")}:
            value = value.replace(spelling, "[redacted]")
        return value
    if isinstance(value, dict):
        return {_redact(name, key): _redact(item, key) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(item, key) for item in value]
    return value


def _response_detail(response: requests.Response) -> object:
    try:
        return response.json()
    except ValueError:
        return response.text[:1000]
