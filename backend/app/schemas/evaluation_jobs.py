from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, model_validator

from app.models.experiments import Status

ElliotMetric = Literal["nDCG", "Recall", "Precision", "HR"]
Cutoff = Literal[10, 20]
# Elliot metric names mapped to the names stored in Polibench, e.g. nDCG@10 -> ndcg@10.
POLIBENCH_METRIC_NAMES: dict[ElliotMetric, str] = {
    "nDCG": "ndcg",
    "Recall": "recall",
    "Precision": "precision",
    "HR": "hit",
}
CUTOFFS: list[Cutoff] = [10, 20]


class EvaluationJobPublic(BaseModel):
    uuid: UUID
    experiment_uuid: UUID
    status: Status
    recs_filename: str
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobClaim(BaseModel):
    uuid: UUID
    pipeline_yaml: str
    metrics: list[ElliotMetric]
    cutoffs: list[Cutoff]


class JobMetric(BaseModel):
    name: ElliotMetric
    k: Cutoff
    value: float


class JobResult(BaseModel):
    metrics: list[JobMetric] | None = None
    report: dict[str, int] | None = None
    error: str | None = None

    @model_validator(mode="after")
    def check_metrics_or_error(self) -> Self:
        if (self.metrics is None) == (self.error is None):
            raise ValueError("Provide either metrics or error")
        return self
