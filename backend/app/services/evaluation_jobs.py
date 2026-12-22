from pathlib import Path
from uuid import UUID

from beanie.operators import In
from fastapi import HTTPException, UploadFile

from app.config.config import settings
from app.models.evaluation_jobs import EvaluationJob
from app.models.experiments import Status
from app.models.users import User
from app.schemas.evaluation_jobs import EvaluationJobPublic
from app.services.experiments import get_experiment_by_uuid

CHUNK_SIZE = 1024 * 1024


def recs_path(job: EvaluationJob) -> Path:
    return settings.RECS_STORAGE_DIR / str(job.uuid)


def _to_public(job: EvaluationJob, experiment_uuid: UUID) -> EvaluationJobPublic:
    return EvaluationJobPublic(
        uuid=job.uuid,
        experiment_uuid=experiment_uuid,
        status=job.status,
        recs_filename=job.recs_filename,
        error_message=job.error_message,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


async def _store_upload(file: UploadFile, path: Path) -> None:
    max_bytes = settings.RECS_MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        while chunk := await file.read(CHUNK_SIZE):
            written += len(chunk)
            if written > max_bytes:
                break
            out.write(chunk)

    if written > max_bytes:
        path.unlink()
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.RECS_MAX_UPLOAD_MB} MB",
        )
    if written == 0:
        path.unlink()
        raise HTTPException(status_code=422, detail="Empty file")


async def submit_recommendations(
    experiment_uuid: UUID, file: UploadFile, user: User
) -> EvaluationJobPublic:
    experiment = await get_experiment_by_uuid(experiment_uuid)
    if experiment.submitted_by_user_id != user.id and not user.is_superuser:
        raise HTTPException(
            status_code=403,
            detail="Only the experiment owner can upload recommendations",
        )
    if experiment.pipeline_id is None:
        raise HTTPException(
            status_code=422,
            detail="Experiment has no pipeline to evaluate against",
        )
    active_job = await EvaluationJob.find_one(
        EvaluationJob.experiment_id == experiment.id,
        In(EvaluationJob.status, [Status.QUEUED, Status.RUNNING]),
    )
    if active_job is not None:
        raise HTTPException(
            status_code=409,
            detail="An evaluation is already queued or running for this experiment",
        )

    job = EvaluationJob(
        experiment_id=experiment.id,
        recs_filename=file.filename or "recommendations.tsv",
    )
    await _store_upload(file, recs_path(job))
    await job.create()

    experiment.status = Status.QUEUED
    experiment.finished_at = None
    await experiment.save()
    return _to_public(job, experiment.uuid)


async def list_evaluation_jobs(experiment_uuid: UUID) -> list[EvaluationJobPublic]:
    experiment = await get_experiment_by_uuid(experiment_uuid)
    jobs = (
        await EvaluationJob.find(EvaluationJob.experiment_id == experiment.id)
        .sort(-EvaluationJob.created_at)
        .to_list()
    )
    return [_to_public(job, experiment.uuid) for job in jobs]
