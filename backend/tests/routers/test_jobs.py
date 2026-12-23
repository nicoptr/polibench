from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from beanie.operators import Set
from httpx import AsyncClient

from app.config.config import settings
from app.models import EvaluationJob, Pipeline
from tests.routers.test_experiments import _create_experiment, _upload_recs

API = settings.API_V1_STR
TOKEN = "minos-test-token"
RECS = b"1\t10\t0.9\n"


@pytest.fixture
def recs_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings, "RECS_STORAGE_DIR", tmp_path)
    return tmp_path


@pytest.fixture
def minos_headers(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setattr(settings, "MINOS_API_TOKEN", TOKEN)
    return {"Authorization": f"Bearer {TOKEN}"}


async def _queue_job(client: AsyncClient, headers: dict[str, str]) -> tuple[str, str]:
    exp_uuid = await _create_experiment(client, headers)
    resp = await _upload_recs(client, headers, exp_uuid, RECS)
    return exp_uuid, resp.json()["uuid"]


async def _get_job(job_uuid: str) -> EvaluationJob:
    job = await EvaluationJob.find_one(EvaluationJob.uuid == UUID(job_uuid))
    assert job is not None
    return job


async def _expire_lease(job_uuid: str, attempts: int) -> None:
    job = await _get_job(job_uuid)
    job.locked_until = datetime.now(UTC) - timedelta(seconds=1)
    job.attempts = attempts
    await job.save()


async def _experiment_status(
    client: AsyncClient, headers: dict[str, str], exp_uuid: str
) -> str:
    resp = await client.get(f"{API}/experiments/{exp_uuid}", headers=headers)
    return resp.json()["status"]


@pytest.mark.anyio
async def test_rejects_missing_token(client: AsyncClient, minos_headers) -> None:
    resp = await client.post(f"{API}/jobs/claim")
    assert resp.status_code == 401


@pytest.mark.anyio
async def test_rejects_wrong_token(client: AsyncClient, minos_headers) -> None:
    resp = await client.post(
        f"{API}/jobs/claim", headers={"Authorization": "Bearer wrong"}
    )
    assert resp.status_code == 401


@pytest.mark.anyio
async def test_rejects_everything_when_token_unset(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "MINOS_API_TOKEN", None)
    resp = await client.post(
        f"{API}/jobs/claim", headers={"Authorization": "Bearer anything"}
    )
    assert resp.status_code == 401


@pytest.mark.anyio
async def test_claim_returns_204_when_queue_is_empty(
    client: AsyncClient, minos_headers: dict[str, str]
) -> None:
    resp = await client.post(f"{API}/jobs/claim", headers=minos_headers)
    assert resp.status_code == 204


@pytest.mark.anyio
async def test_claim_returns_job_and_takes_the_lease(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    exp_uuid, job_uuid = await _queue_job(client, superuser_token_headers)

    resp = await client.post(f"{API}/jobs/claim", headers=minos_headers)

    assert resp.status_code == 200
    body = resp.json()
    assert body["uuid"] == job_uuid
    assert "parse_csv" in body["pipeline_yaml"]
    assert body["metrics"] == ["nDCG", "Recall", "Precision", "HR"]
    assert body["cutoffs"] == [10, 20]
    job = await _get_job(job_uuid)
    assert job.status == "running"
    assert job.attempts == 1
    assert job.locked_until is not None
    assert job.started_at is not None
    assert (
        await _experiment_status(client, superuser_token_headers, exp_uuid) == "running"
    )

    again = await client.post(f"{API}/jobs/claim", headers=minos_headers)
    assert again.status_code == 204


@pytest.mark.anyio
async def test_claim_reclaims_expired_lease(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    _, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)
    await _expire_lease(job_uuid, attempts=1)

    resp = await client.post(f"{API}/jobs/claim", headers=minos_headers)

    assert resp.status_code == 200
    assert resp.json()["uuid"] == job_uuid
    assert (await _get_job(job_uuid)).attempts == 2


@pytest.mark.anyio
async def test_claim_fails_expired_job_out_of_attempts(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    exp_uuid, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)
    await _expire_lease(job_uuid, attempts=settings.JOB_MAX_ATTEMPTS)

    resp = await client.post(f"{API}/jobs/claim", headers=minos_headers)

    assert resp.status_code == 204
    job = await _get_job(job_uuid)
    assert job.status == "failed"
    assert job.error_message == "too many attempts"
    assert job.finished_at is not None
    assert await _experiment_status(client, superuser_token_headers, exp_uuid) == "failed"


@pytest.mark.anyio
async def test_claim_fails_job_whose_pipeline_has_no_yaml(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    exp_uuid, job_uuid = await _queue_job(client, superuser_token_headers)
    await Pipeline.find_all().update(Set({Pipeline.yaml_raw: None}))

    resp = await client.post(f"{API}/jobs/claim", headers=minos_headers)

    assert resp.status_code == 204
    job = await _get_job(job_uuid)
    assert job.status == "failed"
    assert job.error_message is not None
    assert await _experiment_status(client, superuser_token_headers, exp_uuid) == "failed"


@pytest.mark.anyio
async def test_heartbeat_extends_the_lease(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    _, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)
    await _expire_lease(job_uuid, attempts=1)

    resp = await client.post(f"{API}/jobs/{job_uuid}/heartbeat", headers=minos_headers)

    assert resp.status_code == 204
    locked_until = (await _get_job(job_uuid)).locked_until
    assert locked_until is not None
    assert locked_until.replace(tzinfo=UTC) > datetime.now(UTC)


@pytest.mark.anyio
async def test_heartbeat_rejects_job_not_running(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    _, job_uuid = await _queue_job(client, superuser_token_headers)

    resp = await client.post(f"{API}/jobs/{job_uuid}/heartbeat", headers=minos_headers)

    assert resp.status_code == 409


@pytest.mark.anyio
async def test_download_recommendations_returns_uploaded_file(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    _, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)

    resp = await client.get(
        f"{API}/jobs/{job_uuid}/recommendations", headers=minos_headers
    )

    assert resp.status_code == 200
    assert resp.content == RECS


@pytest.mark.anyio
async def test_download_recommendations_unknown_job(
    client: AsyncClient, minos_headers: dict[str, str]
) -> None:
    resp = await client.get(
        f"{API}/jobs/00000000-0000-0000-0000-000000000000/recommendations",
        headers=minos_headers,
    )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_result_with_metrics_completes_job_and_experiment(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    exp_uuid, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)

    resp = await client.post(
        f"{API}/jobs/{job_uuid}/result",
        json={
            "metrics": [
                {"name": "nDCG", "k": 10, "value": 0.24},
                {"name": "HR", "k": 20, "value": 0.5},
            ],
            "report": {"dropped_rows": 12, "users_without_recommendations": 3},
        },
        headers=minos_headers,
    )

    assert resp.status_code == 204
    metrics_resp = await client.get(f"{API}/experiments/{exp_uuid}/metrics")
    test_metrics = metrics_resp.json()["metrics_by_split"]["test"]
    assert {(m["metric"], m["k"], m["value"], m["direction"]) for m in test_metrics} == {
        ("ndcg@10", 10, 0.24, "max"),
        ("hit@20", 20, 0.5, "max"),
    }
    job = await _get_job(job_uuid)
    assert job.status == "finished"
    assert job.locked_until is None
    assert job.finished_at is not None
    assert job.report == {"dropped_rows": 12, "users_without_recommendations": 3}
    assert (
        await _experiment_status(client, superuser_token_headers, exp_uuid) == "finished"
    )


@pytest.mark.anyio
async def test_result_with_error_fails_job_and_experiment(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    exp_uuid, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)

    resp = await client.post(
        f"{API}/jobs/{job_uuid}/result",
        json={"error": "split failed"},
        headers=minos_headers,
    )

    assert resp.status_code == 204
    job = await _get_job(job_uuid)
    assert job.status == "failed"
    assert job.error_message == "split failed"
    assert await _experiment_status(client, superuser_token_headers, exp_uuid) == "failed"


@pytest.mark.anyio
async def test_result_rejects_job_not_running(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
) -> None:
    _, job_uuid = await _queue_job(client, superuser_token_headers)

    resp = await client.post(
        f"{API}/jobs/{job_uuid}/result",
        json={"error": "split failed"},
        headers=minos_headers,
    )

    assert resp.status_code == 409


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [
        {"metrics": [{"name": "MAP", "k": 10, "value": 0.1}]},
        {"metrics": [{"name": "nDCG", "k": 5, "value": 0.1}]},
        {"metrics": [], "error": "both"},
        {},
    ],
)
async def test_result_rejects_invalid_body(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
    minos_headers: dict[str, str],
    recs_dir: Path,
    body: dict,
) -> None:
    _, job_uuid = await _queue_job(client, superuser_token_headers)
    await client.post(f"{API}/jobs/claim", headers=minos_headers)

    resp = await client.post(
        f"{API}/jobs/{job_uuid}/result", json=body, headers=minos_headers
    )

    assert resp.status_code == 422
