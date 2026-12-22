from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.models.experiments import Status


class EvaluationJobPublic(BaseModel):
    uuid: UUID
    experiment_uuid: UUID
    status: Status
    recs_filename: str
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
