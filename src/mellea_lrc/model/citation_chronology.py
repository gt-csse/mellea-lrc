"""Source-order citation chronology, including unsupported authority boundaries."""

from mellea_lrc.model.citations import CitationVariant
from mellea_lrc.parsing.events import events


def citation_chronology(
    text: str, citations: tuple[CitationVariant, ...]
) -> list[tuple[int, int, CitationVariant | None]]:
    """Keep recognized citations without a native occurrence as barriers."""
    stream = [(item.site_span.start, item.site_span.end, item) for item in citations]
    for event in events(text):
        start, end = event.span()
        if not any(item.site_span.start <= start < item.site_span.end for item in citations):
            stream.append((start, end, None))
    return sorted(stream, key=lambda item: (item[0], item[1]))
