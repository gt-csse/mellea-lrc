"""Domain models for CourtListener opinion clusters."""

from dataclasses import dataclass, field
from urllib.parse import urljoin

COURTLISTENER_PUBLIC_ORIGIN = "https://www.courtlistener.com/"
OPINION_TEXT_FIELDS = (
    "html_with_citations",
    "html",
    "html_lawbox",
    "html_columbia",
    "html_anon_2020",
    "xml_harvard",
    "plain_text",
)


def courtlistener_opinion_url(absolute_url: str | None) -> str | None:
    """Resolve CourtListener's public opinion path to its canonical absolute URL."""
    return urljoin(COURTLISTENER_PUBLIC_ORIGIN, absolute_url) if absolute_url else None


@dataclass(frozen=True, slots=True)
class CourtListenerOpinionClusterCitation:
    """One reporter citation attached to an opinion cluster."""

    volume: str
    reporter: str
    page: str
    cite_type: str | None = field(default=None, metadata={"omit_when_none": True})


@dataclass(frozen=True, slots=True)
class CourtListenerOpinionCluster:
    """One CourtListener opinion cluster returned by a retrieval route."""

    cluster_id: str | None = None
    opinion_url: str | None = None
    case_name: str | None = None
    date_filed: str | None = None
    court: str | None = None
    court_id: str | None = None
    docket_id: str | None = None
    citations: tuple[CourtListenerOpinionClusterCitation, ...] = ()
    sub_opinion_ids: tuple[str, ...] = ()
    case_name_full: str | None = field(default=None, metadata={"omit_when_none": True})

    @property
    def year(self) -> str | None:
        """Return the filing-year prefix when the upstream date provides one."""
        return self.date_filed[:4] if self.date_filed else None


@dataclass(frozen=True, slots=True)
class CourtListenerOpinion:
    """One CourtListener sub-opinion with citation-aware HTML."""

    opinion_id: str
    cluster_id: str | None
    opinion_type: str
    html_with_citations: str
    ordering_key: int | None = None
    html: str | None = field(default=None, metadata={"omit_when_none": True})
    html_lawbox: str | None = field(default=None, metadata={"omit_when_none": True})
    html_columbia: str | None = field(default=None, metadata={"omit_when_none": True})
    html_anon_2020: str | None = field(default=None, metadata={"omit_when_none": True})
    xml_harvard: str | None = field(default=None, metadata={"omit_when_none": True})
    plain_text: str | None = field(default=None, metadata={"omit_when_none": True})

    @property
    def text_field(self) -> str | None:
        """Identify the first available text representation without changing it."""
        return next((name for name in OPINION_TEXT_FIELDS if (getattr(self, name) or "").strip()), None)
