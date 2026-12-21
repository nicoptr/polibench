import pytest
from httpx import AsyncClient

from app.config.config import settings
from tests.utils import set_experiment_metrics

API = settings.API_V1_STR


async def _create_dataset(client, headers) -> str:
    resp = await client.post(
        f"{API}/datasets",
        json={"name": "TestDS", "task": "ranking"},
        headers=headers,
    )
    assert resp.status_code == 200
    return resp.json()["uuid"]


async def _create_dataset_version(client, headers, dataset_uuid: str) -> tuple[str, str]:
    resp = await client.post(
        f"{API}/datasets/{dataset_uuid}/versions",
        json={
            "version": "1.0",
            "status": "ready",
            "pipeline_yaml_raw": """
pipeline:
  - name: parse
    operation: parse_csv
""".strip(),
        },
        headers=headers,
    )
    assert resp.status_code == 200
    version_uuid = resp.json()["uuid"]

    pipelines_resp = await client.get(f"{API}/dataset-versions/{version_uuid}/pipelines")
    assert pipelines_resp.status_code == 200
    pipelines = pipelines_resp.json()
    assert len(pipelines) >= 1
    return version_uuid, pipelines[0]["uuid"]


async def _create_model(client, headers, name: str = "BPR-MF") -> str:
    resp = await client.post(
        f"{API}/ml-models",
        json={"name": name, "family": "matrix_factorization"},
        headers=headers,
    )
    assert resp.status_code == 200
    return resp.json()["uuid"]


@pytest.mark.anyio
async def test_submit_experiment_and_metrics_then_get_detail(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
) -> None:
    dataset_uuid = await _create_dataset(client, superuser_token_headers)
    dataset_version_uuid, pipeline_uuid = await _create_dataset_version(
        client,
        superuser_token_headers,
        dataset_uuid,
    )
    model_uuid = await _create_model(client, superuser_token_headers)

    exp_resp = await client.post(
        f"{API}/experiments",
        json={
            "pipeline_uuid": pipeline_uuid,
            "model_uuid": model_uuid,
            "run_name": "run-001",
            "seed": 42,
            "training_config": {"factors": 64, "lr": 0.01},
        },
        headers=superuser_token_headers,
    )
    assert exp_resp.status_code == 200
    exp_data = exp_resp.json()

    assert "uuid" in exp_data
    assert "_id" not in exp_data
    assert exp_data["dataset_uuid"] == dataset_uuid
    assert exp_data["dataset_version_uuid"] == dataset_version_uuid
    assert exp_data["pipeline_uuid"] == pipeline_uuid
    assert exp_data["model_uuid"] == model_uuid
    assert exp_data["status"] == "queued"
    experiment_uuid = exp_data["uuid"]

    await set_experiment_metrics(
        experiment_uuid,
        [
            {
                "split": "test",
                "metric": "ndcg@10",
                "k": 10,
                "value": 0.4512,
                "direction": "max",
            },
            {
                "split": "test",
                "metric": "recall@20",
                "k": 20,
                "value": 0.3201,
                "direction": "max",
            },
            {
                "split": "validation",
                "metric": "ndcg@10",
                "k": 10,
                "value": 0.4380,
                "direction": "max",
            },
        ],
    )

    get_resp = await client.get(f"{API}/experiments/{experiment_uuid}/metrics")
    assert get_resp.status_code == 200
    get_data = get_resp.json()
    assert get_data["experiment_uuid"] == experiment_uuid
    assert len(get_data["metrics_by_split"]["test"]) == 2
    assert (
        get_data["metrics_by_split"]["test"][0]["dataset_version_uuid"]
        == dataset_version_uuid
    )


@pytest.mark.anyio
async def test_setting_metrics_replaces_previous_ones(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
) -> None:
    dataset_uuid = await _create_dataset(client, superuser_token_headers)
    _, pipeline_uuid = await _create_dataset_version(
        client,
        superuser_token_headers,
        dataset_uuid,
    )
    model_uuid = await _create_model(client, superuser_token_headers)
    create_resp = await client.post(
        f"{API}/experiments",
        json={"pipeline_uuid": pipeline_uuid, "model_uuid": model_uuid},
        headers=superuser_token_headers,
    )
    exp_uuid = create_resp.json()["uuid"]
    metric = {"split": "test", "metric": "ndcg@10", "k": 10, "direction": "max"}

    await set_experiment_metrics(exp_uuid, [{**metric, "value": 0.1}])
    await set_experiment_metrics(exp_uuid, [{**metric, "value": 0.2}])

    resp = await client.get(f"{API}/experiments/{exp_uuid}/metrics")
    test_metrics = resp.json()["metrics_by_split"]["test"]
    assert [m["value"] for m in test_metrics] == [0.2]


@pytest.mark.anyio
async def test_get_experiment_public(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
) -> None:
    dataset_uuid = await _create_dataset(client, superuser_token_headers)
    dataset_version_uuid, pipeline_uuid = await _create_dataset_version(
        client,
        superuser_token_headers,
        dataset_uuid,
    )
    model_uuid = await _create_model(client, superuser_token_headers, name="EASE")

    create_resp = await client.post(
        f"{API}/experiments",
        json={"pipeline_uuid": pipeline_uuid, "model_uuid": model_uuid},
        headers=superuser_token_headers,
    )
    assert create_resp.status_code == 200
    exp_uuid = create_resp.json()["uuid"]

    get_resp = await client.get(
        f"{API}/experiments/{exp_uuid}",
        headers=superuser_token_headers,
    )
    assert get_resp.status_code == 200
    data = get_resp.json()
    assert data["uuid"] == exp_uuid
    assert data["dataset_uuid"] == dataset_uuid
    assert data["dataset_version_uuid"] == dataset_version_uuid
    assert data["pipeline_uuid"] == pipeline_uuid
    assert data["model_uuid"] == model_uuid
    assert "_id" not in data


@pytest.mark.anyio
async def test_submit_experiment_invalid_pipeline_uuid(
    client: AsyncClient,
    superuser_token_headers: dict[str, str],
) -> None:
    fake_uuid = "00000000-0000-0000-0000-000000000000"
    model_uuid = await _create_model(client, superuser_token_headers, name="SASRec")

    resp = await client.post(
        f"{API}/experiments",
        json={"pipeline_uuid": fake_uuid, "model_uuid": model_uuid},
        headers=superuser_token_headers,
    )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_submit_experiment_requires_auth(client: AsyncClient) -> None:
    resp = await client.post(
        f"{API}/experiments",
        json={
            "pipeline_uuid": "00000000-0000-0000-0000-000000000001",
            "model_uuid": "00000000-0000-0000-0000-000000000002",
        },
    )
    assert resp.status_code == 401
