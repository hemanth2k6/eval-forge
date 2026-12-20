"""Tests for Project CRUD endpoints."""

import uuid

from fastapi.testclient import TestClient


def test_project_crud_lifecycle(client: TestClient) -> None:
    # Create
    create_resp = client.post(
        "/api/v1/projects",
        json={"name": "  Support Bot  ", "description": "Customer QA evals"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["name"] == "Support Bot"
    assert created["description"] == "Customer QA evals"
    project_id = created["id"]

    # Duplicate name -> 409
    dup_resp = client.post("/api/v1/projects", json={"name": "Support Bot"})
    assert dup_resp.status_code == 409

    # Get
    get_resp = client.get(f"/api/v1/projects/{project_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == project_id

    # List & pagination
    client.post("/api/v1/projects", json={"name": "Search Eval"})
    list_resp = client.get("/api/v1/projects?limit=1&offset=0")
    assert list_resp.status_code == 200
    page = list_resp.json()
    assert page["total"] == 2
    assert page["limit"] == 1
    assert page["offset"] == 0
    assert len(page["items"]) == 1

    # Limit above configured max -> 422
    assert client.get("/api/v1/projects?limit=999").status_code == 422

    # Partial update
    patch_resp = client.patch(
        f"/api/v1/projects/{project_id}",
        json={"description": "Updated description"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["name"] == "Support Bot"
    assert patch_resp.json()["description"] == "Updated description"

    # Explicit null name -> 422
    assert client.patch(f"/api/v1/projects/{project_id}", json={"name": None}).status_code == 422

    # Rename conflict -> 409
    assert (
        client.patch(f"/api/v1/projects/{project_id}", json={"name": "Search Eval"}).status_code
        == 409
    )

    # Delete cascades dataset
    ds_resp = client.post(
        "/api/v1/datasets",
        json={"project_id": project_id, "name": "golden"},
    )
    assert ds_resp.status_code == 201
    dataset_id = ds_resp.json()["id"]

    del_resp = client.delete(f"/api/v1/projects/{project_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 404


def test_project_not_found_and_validation(client: TestClient) -> None:
    missing_id = uuid.uuid4()
    assert client.get(f"/api/v1/projects/{missing_id}").status_code == 404
    assert client.patch(f"/api/v1/projects/{missing_id}", json={"name": "x"}).status_code == 404
    assert client.delete(f"/api/v1/projects/{missing_id}").status_code == 404
    assert client.post("/api/v1/projects", json={"name": "   "}).status_code == 422
