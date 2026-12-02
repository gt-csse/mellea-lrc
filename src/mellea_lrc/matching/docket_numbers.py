"""Shared docket search candidate scoring."""

from rapidfuzz.distance import Levenshtein

MINIMUM_SIMILARITY_PERCENT = 40.0


def docket_number_similarity(source: str, candidate: str | None) -> float:
    """Measure agreement after folding case and removing layout whitespace."""
    if not candidate:
        return 0.0
    written = "".join(source.casefold().split())
    retrieved = "".join(candidate.casefold().split())
    return Levenshtein.normalized_similarity(written, retrieved) * 100.0
