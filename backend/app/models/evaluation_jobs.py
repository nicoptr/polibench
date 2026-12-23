from datetime import UTC, datetime
from typing import Annotated
from uuid import UUID, uuid4

from beanie import Document, Indexed, PydanticObjectId
from pydantic import Field
from pymongo import IndexModel

from app.models.experiments import Status


class EvaluationJob(Document):
    uuid: Annotated[UUID, Indexed(unique=True)] = Field(default_factory=uuid4)
    experiment_id: Annotated[PydanticObjectId, Indexed()]
    status: Status = Status.QUEUED
    recs_filename: str
    attempts: int = 0
    # Lease held by the evaluation service while the job is running.
    locked_until: datetime | None = None
    error_message: str | None = None
    report: dict[str, int] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    finished_at: datetime | None = None

    class Settings:
        name = "evaluation_jobs"
        indexes = [IndexModel([("status", 1), ("locked_until", 1)])]
