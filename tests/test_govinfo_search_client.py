"""Verify direct GovInfo search and credential-safe response handling."""

import json

import pytest
import requests

from mellea_lrc.govinfo import GovInfoClient, GovInfoConfig, GovInfoError

_KEY = "test key+credential"
_ENCODED_KEY = "test%20key%2Bcredential"


class Session:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _response(payload, *, status=200, retry_after=None):
    response = requests.Response()
    response.status_code = status
    response.url = f"https://api.govinfo.gov/search?api_key={_ENCODED_KEY}"
    response.encoding = "utf-8"
    response._content = json.dumps(payload).encode("utf-8")
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    return response


def test_posts_package_search_and_redacts_returned_envelope():
    session = Session(
        _response(
            {
                "count": 2,
                "offsetMark": "next",
                "results": [
                    {
                        "packageId": "USCOURTS-mad-24-cv-123",
                        "nested": [f"https://api.govinfo.gov/search?api_key={_ENCODED_KEY}"],
                    }
                ],
                "metadata": {"echo": _KEY},
            }
        )
    )
    config = GovInfoConfig(api_key=_KEY)
    page = GovInfoClient(config, session=session).search("collection:uscourts", offset_mark="old")

    ((url, request),) = session.calls
    assert url == "https://api.govinfo.gov/search"
    assert request["params"] == {"api_key": _KEY}
    assert request["json"] == {
        "query": "collection:uscourts",
        "pageSize": 100,
        "offsetMark": "old",
        "resultLevel": "package",
        "sorts": [{"field": "score", "sortOrder": "DESC"}],
    }
    assert request["allow_redirects"] is False
    assert page.count == 2
    assert page.next_offset_mark == "next"
    assert page.results[0]["nested"] == ["https://api.govinfo.gov/search?api_key=[redacted]"]
    assert page.raw_json["metadata"] == {"echo": "[redacted]"}
    assert _KEY not in repr(config)


def test_http_errors_retain_retry_after_without_credentials():
    session = Session(_response({"detail": _KEY}, status=429, retry_after="240"))
    with pytest.raises(GovInfoError) as caught:
        GovInfoClient(GovInfoConfig(api_key=_KEY), session=session).search("query")

    error = caught.value
    assert error.upstream_status_code == 429
    assert error.retry_after_seconds == 240
    assert error.upstream_detail == {"detail": "[redacted]"}
    assert _ENCODED_KEY not in error.url


def test_transport_failure_redacts_original_request_error():
    session = Session(requests.Timeout(f"Timed out with {_KEY}"))
    with pytest.raises(GovInfoError) as caught:
        GovInfoClient(GovInfoConfig(api_key=_KEY), session=session).search("query")

    error = caught.value
    assert error.failure_type == "transport_error"
    assert error.upstream_detail == "Timed out with [redacted]"
    assert error.__suppress_context__ is True


def test_invalid_page_diagnostics_redact_credentials():
    session = Session(_response({"count": True, "results": [{"echo": _ENCODED_KEY}]}))
    with pytest.raises(GovInfoError) as caught:
        GovInfoClient(GovInfoConfig(api_key=_KEY), session=session).search("query")

    assert caught.value.failure_type == "invalid_payload"
    assert caught.value.upstream_detail["results"] == [{"echo": "[redacted]"}]


def test_granule_requests_use_only_validated_ids_and_configured_origin():
    package = "USCOURTS-mad-1_20-cv-12345"
    granule = f"{package}-0"

    class GranuleSession:
        def __init__(self):
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append((url, kwargs))
            if url.endswith("/summary"):
                response = _response({"packageId": package, "granuleId": granule, "dateIssued": "2021-08-01"})
            elif url.endswith("/pdf"):
                response = _response({})
                response._content = b"%PDF-1.4"
            else:
                response = _response(
                    {
                        "count": 2,
                        "granules": [{"granuleId": granule}],
                        "nextPage": "https://untrusted.example/path?offsetMark=opaque",
                    }
                )
            response._content_consumed = True
            return response

    session = GranuleSession()
    client = GovInfoClient(GovInfoConfig(api_key=_KEY), session=session)
    page = client.list_granules(package)
    assert page.next_offset_mark == "opaque"
    assert client.get_granule_summary(package, granule)["dateIssued"] == "2021-08-01"
    assert client.download_granule_pdf(package, granule) == b"%PDF-1.4"
    assert [url for url, _ in session.calls] == [
        f"https://api.govinfo.gov/packages/{package}/granules",
        f"https://api.govinfo.gov/packages/{package}/granules/{granule}/summary",
        f"https://api.govinfo.gov/packages/{package}/granules/{granule}/pdf",
    ]
    assert all(options["allow_redirects"] is False for _, options in session.calls)
    assert session.calls[-1][1]["stream"] is True
    with pytest.raises(ValueError, match="invalid path character"):
        client.download_granule_pdf(package, "..%2Fpublisher")
    assert len(session.calls) == 3
