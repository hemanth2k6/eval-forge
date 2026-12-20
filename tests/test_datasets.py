"""Tests for Dataset CRUD endpoints."""

import uuid

from fastapi.testclient import TestClient


def _create_project(client: TestClient, name: str = "proj") -> str:
    resp = client.post("/api/v1/projects", json={"name": name})
    assert resp.status_code == 201
    return resp.json()["id"]


def test_dataset_crud_and_filtering(client: TestClient) -> None:
    p1 = _create_project(client, "project-one")
    p2 = _create_project(client, "project-two")

    # Missing project -> 404
    assert (
        client.post(
            "/api/v1/datasets",
            json={"project_id": str(uuid.uuid4()), "name": "orphan"},
        ).status_code
        == 404
    )

    # Create
    create_resp = client.post(
        "/api/v1/datasets",
        json={
            "project_id": p1,
            "name": "rag-golden",
            "description": "Golden RAG answers",
            "metadata": {"version": 1, "owner": "eval-team"},
        },
    )
    assert create_resp.status_code == 201
    ds1 = create_resp.json()
    assert ds1["metadata"] == {"version": 1, "owner": "eval-team"}
    assert ds1["item_count"] == 0

    # Duplicate name within same project -> 409
    assert (
        client.post("/api/v1/datasets", json={"project_id": p1, "name": "rag-golden"}).status_code
        == 409
    )

    # Same name allowed in different project
    ds2_resp = client.post(
        "/api/v1/datasets",
        json={"project_id": p2, "name": "rag-golden"},
    )
    assert ds2_resp.status_code == 201

    # Add items to ds1 and verify item_count on get and list
    for idx in range(2):
        r = client.post(
            f"/api/v1/datasets/{ds1['id']}/items",
            json={"input": f"Q{idx}"},
        )
        assert r.status_code == 201

    fetched = client.get(f"/api/v1/datasets/{ds1['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["item_count"] == 2

    filtered = client.get(f"/api/v1/datasets?project_id={p1}")
    assert filtered.status_code == 200
    data = filtered.json()
    assert data["total"] == 1
    assert data["items"][0]["id"] == ds1["id"]
    assert data["items"][0]["item_count"] == 2

    # Patch metadata and description
    patch_resp = client.patch(
        f"/api/v1/datasets/{ds1['id']}",
        json={"metadata": {"version": 2}},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["metadata"] == {"version": 2}
    assert patch_resp.json()["description"] == "Golden RAG answers"
    assert patch_resp.json()["item_count"] == 2

    # Null metadata -> 422
    assert client.patch(f"/api/v1/datasets/{ds1['id']}", json={"metadata": None}).status_code == 422

    # Delete
    assert client.delete(f"/api/v1/datasets/{ds1['id']}").status_code == 204
    assert client.get(f"/api/v1/datasets/{ds1['id']}").status_code == 404
    assert client.delete(f"/api/v1/datasets/{ds1['id']}").status_code == 404
