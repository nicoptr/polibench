from uuid import UUID

from fastapi import APIRouter, Depends, Response
from fastapi.responses import FileResponse

from app.auth.auth import verify_minos_token
from app.schemas.evaluation_jobs import JobClaim, JobResult
from app.services import evaluation_jobs as eval_service

router = APIRouter(dependencies=[Depends(verify_minos_token)])


@router.post(
    "/claim",
    response_model=JobClaim,
    responses={204: {"description": "No job to evaluate"}},
)
async def claim_job() -> JobClaim | Response:
    claim = await eval_service.claim_next_job()
    if claim is None:
        return Response(status_code=204)
    return claim


@router.get("/{job_uuid}/recommendations", response_class=FileResponse)
async def download_recommendations(job_uuid: UUID) -> FileResponse:
    job = await eval_service.get_running_job(job_uuid)
    return FileResponse(eval_service.recs_path(job), filename=job.recs_filename)


@router.post("/{job_uuid}/heartbeat", status_code=204)
async def heartbeat(job_uuid: UUID) -> None:
    await eval_service.extend_lease(job_uuid)


@router.post("/{job_uuid}/result", status_code=204)
async def submit_result(job_uuid: UUID, data: JobResult) -> None:
    await eval_service.record_result(job_uuid, data)
