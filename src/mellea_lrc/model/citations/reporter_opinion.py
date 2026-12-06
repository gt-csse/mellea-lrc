"""CourtListener writings retrieved for a confirmed reporter-root identity."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mellea_lrc.courtlistener.opinion_models import CourtListenerOpinion

REPORTER_OPINION_RETRIEVAL = "validate_all_citation_content.prepare_root_opinions.retrieve_opinions"
CourtListenerId = Annotated[str, Field(pattern=r"^[0-9]+$")]


class OpinionRetrievalOutcome(StrEnum):
    RETRIEVED = "retrieved"
    NOT_FOUND = "not_found"
    EMPTY_TEXT = "empty_text"


class RetrievedReporterOpinion(BaseModel):
    """An exact subopinion response or a recorded provider miss."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    opinion_id: CourtListenerId
    cluster_id: CourtListenerId
    outcome: OpinionRetrievalOutcome
    response: CourtListenerOpinion | None = None

    @property
    def text_field(self) -> str | None:
        return self.response.text_field if self.response is not None else None

    @model_validator(mode="after")
    def _validate_response(self) -> Self:
        if self.response is None:
            expected = OpinionRetrievalOutcome.NOT_FOUND
        else:
            if self.response.opinion_id != self.opinion_id:
                raise ValueError("Retrieved opinion ID must match the requested opinion")
            if self.response.cluster_id != self.cluster_id:
                raise ValueError("Retrieved opinion must belong to the selected cluster")
            expected = (
                OpinionRetrievalOutcome.RETRIEVED if self.text_field else OpinionRetrievalOutcome.EMPTY_TEXT
            )
        if self.outcome is not expected:
            raise ValueError("Opinion retrieval outcome must reflect the saved response and text")
        return self


class ReporterRootOpinionRetrieval(BaseModel):
    """The selected original cluster and its distinct retrieved writings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str
    identity_node_id: str
    candidate_index: int = Field(ge=0)
    cluster_id: CourtListenerId
    sub_opinion_ids: tuple[CourtListenerId, ...]
    opinions: tuple[RetrievedReporterOpinion, ...]

    @model_validator(mode="after")
    def _validate_writings(self) -> Self:
        if tuple(dict.fromkeys(self.sub_opinion_ids)) != tuple(item.opinion_id for item in self.opinions):
            raise ValueError("Each distinct subopinion needs one ordered retrieval outcome")
        if any(item.cluster_id != self.cluster_id for item in self.opinions):
            raise ValueError("All retrieved opinions must belong to the selected cluster")
        return self
