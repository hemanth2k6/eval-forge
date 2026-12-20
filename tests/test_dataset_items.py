"""Tests for DatasetItem CRUD endpoints."""

import uuid

from fastapi.testclient import TestClient


def _create_dataset(client: TestClient, project_name: str, dataset_name: str) -> str:
    proj = client.post("/api/v1/projects", json={"name": project_name}).json()
    ds = client.post(
        "/api/v1/datasets",
        json={"project_id": proj["id"], "name": dataset_name},
    ).json()
    return ds["id"]


def test_dataset_item_crud_and_isolation(client: TestClient) -> None:
    ds_a = _create_dataset(client, "proj-items", "ds-a")
    ds_b = _create_dataset(client, "proj-items-b", "ds-b")

    # Missing dataset -> 404
    assert (
        client.post(f"/api/v1/datasets/{uuid.uuid4()}/items", json={"input": "hi"}).status_code
        == 404
    )

    # Create structured item
    create_resp = client.post(
        f"/api/v1/datasets/{ds_a}/items",
        json={
            "input": {"messages": [{"role": "user", "content": "Capital of France?"}]},
            "expected_output": "Paris",
            "metadata": {"source": "manual", "tags": ["geo"]},
        },
    )
    assert create_resp.status_code == 201
    item = create_resp.json()
    item_id = item["id"]
    assert item["expected_output"] == "Paris"
    assert item["metadata"] == {"source": "manual", "tags": ["geo"]}

    # Validation errors
    assert client.post(f"/api/v1/datasets/{ds_a}/items", json={"input": "  "}).status_code == 422
    assert client.post(f"/api/v1/datasets/{ds_a}/items", json={"input": None}).status_code == 422

    # Cross-dataset isolation
    assert client.get(f"/api/v1/datasets/{ds_b}/items/{item_id}").status_code == 404
    assert (
        client.patch(
            f"/api/v1/datasets/{ds_b}/items/{item_id}",
            json={"expected_output": "Lyon"},
        ).status_code
        == 404
    )
    assert client.delete(f"/api/v1/datasets/{ds_b}/items/{item_id}").status_code == 404

    # List pagination
    client.post(f"/api/v1/datasets/{ds_a}/items", json={"input": "2+2?", "expected_output": "4"})
    list_resp = client.get(f"/api/v1/datasets/{ds_a}/items?limit=1&offset=0")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 2
    assert len(list_resp.json()["items"]) == 1

    # Partial update leaves expected_output intact when omitted
    patch1 = client.patch(
        f"/api/v1/datasets/{ds_a}/items/{item_id}",
        json={"metadata": {"source": "reviewed"}},
    )
    assert patch1.status_code == 200
    assert patch1.json()["expected_output"] == "Paris"
    assert patch1.json()["metadata"] == {"source": "reviewed"}

    # Explicit null clears nullable expected_output
    patch2 = client.patch(
        f"/api/v1/datasets/{ds_a}/items/{item_id}",
        json={"expected_output": None},
    )
    assert patch2.status_code == 200
    assert patch2.json()["expected_output"] is None

    # Non-nullable fields reject null
    assert (
        client.patch(f"/api/v1/datasets/{ds_a}/items/{item_id}", json={"input": None}).status_code
        == 422
    )
    assert (
        client.patch(
            f"/api/v1/datasets/{ds_a}/items/{item_id}",
            json={"metadata": None},
        ).status_code
        == 422
    )

    # Delete
    assert client.delete(f"/api/v1/datasets/{ds_a}/items/{item_id}").status_code == 204
    assert client.get(f"/api/v1/datasets/{ds_a}/items/{item_id}").status_code == 404
