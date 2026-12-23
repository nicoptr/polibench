from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from beanie.operators import GTE, LT, In, Set
from fastapi import HTTPException, UploadFile
from pymongo import ReturnDocument

from app.config.config import settings
from app.models.evaluation_jobs import EvaluationJob
from app.models.experiments import Experiment, Status
from app.models.metrics import Direction, Split
from app.models.pipelines import Pipeline
from app.models.users import User
from app.schemas.evaluation_jobs import (
    CUTOFFS,
    POLIBENCH_METRIC_NAMES,
    EvaluationJobPublic,
    JobClaim,
    JobResult,
)
from app.schemas.metrics import MetricCreate
from app.services.experiments import get_experiment_by_uuid
from app.services.metrics import replace_experiment_metrics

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


def _lease_end(now: datetime) -> datetime:
    return now + timedelta(seconds=settings.JOB_LEASE_SECONDS)


async def _set_experiment_status(
    job: EvaluationJob, status: Status, finished_at: datetime | None = None
) -> None:
    await Experiment.find_one(Experiment.id == job.experiment_id).update(
        Set({Experiment.status: status, Experiment.finished_at: finished_at})
    )


async def _finish_job(
    job: EvaluationJob,
    status: Status,
    error_message: str | None = None,
    report: dict[str, int] | None = None,
) -> None:
    now = datetime.now(UTC)
    job.status = status
    job.error_message = error_message
    job.report = report
    job.locked_until = None
    job.finished_at = now
    await job.save()
    await _set_experiment_status(job, status, finished_at=now)


async def _fail_exhausted_jobs() -> None:
    jobs = await EvaluationJob.find(
        EvaluationJob.status == Status.RUNNING,
        LT(EvaluationJob.locked_until, datetime.now(UTC)),
        GTE(EvaluationJob.attempts, settings.JOB_MAX_ATTEMPTS),
    ).to_list()
    for job in jobs:
        await _finish_job(job, Status.FAILED, "too many attempts")


async def _claim_oldest_job() -> EvaluationJob | None:
    now = datetime.now(UTC)
    expired_lease = {
        "status": Status.RUNNING,
        "locked_until": {"$lt": now},
        "attempts": {"$lt": settings.JOB_MAX_ATTEMPTS},
    }
    raw = await EvaluationJob.get_motor_collection().find_one_and_update(
        {"$or": [{"status": Status.QUEUED}, expired_lease]},
        {
            "$set": {
                "status": Status.RUNNING,
                "locked_until": _lease_end(now),
                "started_at": now,
                "error_message": None,
            },
            "$inc": {"attempts": 1},
        },
        sort=[("created_at", 1)],
        return_document=ReturnDocument.AFTER,
    )
    return EvaluationJob.model_validate(raw) if raw else None


async def _pipeline_yaml(job: EvaluationJob) -> str | None:
    experiment = await Experiment.get(job.experiment_id)
    if experiment is None or experiment.pipeline_id is None:
        return None
    pipeline = await Pipeline.get(experiment.pipeline_id)
    return pipeline.yaml_raw if pipeline else None


async def claim_next_job() -> JobClaim | None:
    await _fail_exhausted_jobs()
    while job := await _claim_oldest_job():
        pipeline_yaml = await _pipeline_yaml(job)
        if not pipeline_yaml:
            await _finish_job(job, Status.FAILED, "Pipeline has no YAML to evaluate")
            continue
        await _set_experiment_status(job, Status.RUNNING)
        return JobClaim(
            uuid=job.uuid,
            pipeline_yaml=pipeline_yaml,
            metrics=list(POLIBENCH_METRIC_NAMES),
            cutoffs=CUTOFFS,
        )
    return None


async def get_running_job(job_uuid: UUID) -> EvaluationJob:
    job = await EvaluationJob.find_one(EvaluationJob.uuid == job_uuid)
    if job is None:
        raise HTTPException(status_code=404, detail="Evaluation job not found")
    if job.status != Status.RUNNING:
        raise HTTPException(status_code=409, detail="Evaluation job is not running")
    return job


async def extend_lease(job_uuid: UUID) -> None:
    job = await get_running_job(job_uuid)
    job.locked_until = _lease_end(datetime.now(UTC))
    await job.save()


async def record_result(job_uuid: UUID, result: JobResult) -> None:
    job = await get_running_job(job_uuid)
    if result.metrics is None:
        await _finish_job(job, Status.FAILED, result.error)
        return

    experiment = await Experiment.get(job.experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    metrics = [
        MetricCreate(
            split=Split.TEST,
            metric=f"{POLIBENCH_METRIC_NAMES[m.name]}@{m.k}",
            k=m.k,
            value=m.value,
            direction=Direction.MAX,
        )
        for m in result.metrics
    ]
    await replace_experiment_metrics(experiment, metrics)
    await _finish_job(job, Status.FINISHED, report=result.report)
