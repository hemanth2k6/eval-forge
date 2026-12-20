"""Tests for CSV and JSONL dataset import endpoints."""

import uuid

import pytest
from fastapi.testclient import TestClient

from evalforge.config import Settings, get_settings


def _create_dataset(client: TestClient) -> str:
    proj = client.post("/api/v1/projects", json={"name": f"import-proj-{uuid.uuid4()}"}).json()
    ds = client.post(
        "/api/v1/datasets",
        json={"project_id": proj["id"], "name": "imports"},
    ).json()
    return ds["id"]


def test_import_csv_with_bom_quotes_blank_rows_and_extra_columns(client: TestClient) -> None:
    ds_id = _create_dataset(client)
    csv_content = (
        "\ufeffinput,expected_output,metadata,category\r\n"
        '"Hello, world",42,"{""category"": ""explicit"", ""tier"": 1}",ignored\r\n'
        ",,,\r\n"
        '"Line 1\nLine 2",,"",notes\r\n'
    ).encode("utf-8")

    resp = client.post(
        f"/api/v1/datasets/{ds_id}/import",
        files={"file": ("examples.csv", csv_content, "text/csv")},
    )
    assert resp.status_code == 201
    assert resp.json() == {
        "dataset_id": ds_id,
        "format": "csv",
        "imported_count": 2,
        "skipped_blank_rows": 1,
    }

    items = client.get(f"/api/v1/datasets/{ds_id}/items").json()["items"]
    assert len(items) == 2

    by_input = {item["input"]: item for item in items}
    first = by_input["Hello, world"]
    assert first["expected_output"] == "42"
    assert first["metadata"] == {"category": "explicit", "tier": 1}

    second = by_input["Line 1\nLine 2"]
    assert second["expected_output"] is None
    assert second["metadata"] == {"category": "notes"}


def test_import_jsonl_and_ndjson(client: TestClient) -> None:
    ds_id = _create_dataset(client)
    jsonl_content = (
        b'{"input": {"prompt": "hi"}, "expected_output": "hello", '
        b'"metadata": {"lang": "en"}, "source": "seed"}\n'
        b"\n"
        b'{"input": "What is 3*3?", "expected_output": 9}\n'
    )

    resp = client.post(
        f"/api/v1/datasets/{ds_id}/import",
        files={"file": ("data.ndjson", jsonl_content, "application/x-ndjson")},
    )
    assert resp.status_code == 201
    assert resp.json() == {
        "dataset_id": ds_id,
        "format": "jsonl",
        "imported_count": 2,
        "skipped_blank_rows": 1,
    }

    items = client.get(f"/api/v1/datasets/{ds_id}/items").json()["items"]
    assert len(items) == 2
    structured = next(i for i in items if isinstance(i["input"], dict))
    assert structured["metadata"] == {"lang": "en", "source": "seed"}
    scalar = next(i for i in items if isinstance(i["input"], str))
    assert scalar["expected_output"] == 9


def test_import_explicit_format_override(client: TestClient) -> None:
    ds_id = _create_dataset(client)
    resp = client.post(
        f"/api/v1/datasets/{ds_id}/import?format=jsonl",
        files={
            "file": (
                "upload.txt",
                b'{"input": "ping", "expected_output": "pong"}\n',
                "text/plain",
            )
        },
    )
    assert resp.status_code == 201
    assert resp.json()["format"] == "jsonl"
    assert resp.json()["imported_count"] == 1


def test_import_validation_is_atomic(client: TestClient) -> None:
    ds_id = _create_dataset(client)

    # Second CSV row has invalid metadata JSON -> entire import rolled back.
    bad_csv = (
        b"input,expected_output,metadata\n"
        b'valid row,ok,"{}"\n'
        b"bad row,nope,not-json\n"
    )
    resp = client.post(
        f"/api/v1/datasets/{ds_id}/import",
        files={"file": ("bad.csv", bad_csv, "text/csv")},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"]["errors"][0]["row"] == 3
    assert client.get(f"/api/v1/datasets/{ds_id}/items").json()["total"] == 0

    # Second JSONL line misses input -> entire import rolled back.
    bad_jsonl = (
        b'{"input": "ok"}\n'
        b'{"expected_output": "missing input"}\n'
    )
    resp2 = client.post(
        f"/api/v1/datasets/{ds_id}/import",
        files={"file": ("bad.jsonl", bad_jsonl, "application/x-ndjson")},
    )
    assert resp2.status_code == 422
    assert resp2.json()["detail"]["errors"][0]["row"] == 2
    assert client.get(f"/api/v1/datasets/{ds_id}/items").json()["total"] == 0


@pytest.mark.parametrize(
    ("filename", "content", "content_type", "expected_status"),
    [
        ("data.txt", b"input\nhello\n", "text/plain", 400),
        ("no_input.csv", b"question,answer\nhi,bye\n", "text/csv", 400),
        ("empty.csv", b"input,expected_output\n", "text/csv", 400),
        ("empty.jsonl", b"\n  \n", "application/x-ndjson", 400),
        ("invalid.csv", b"\xff\xfe", "text/csv", 400),
    ],
)
def test_import_bad_files(
    client: TestClient,
    filename: str,
    content: bytes,
    content_type: str,
    expected_status: int,
) -> None:
    ds_id = _create_dataset(client)
    resp = client.post(
        f"/api/v1/datasets/{ds_id}/import",
        files={"file": (filename, content, content_type)},
    )
    assert resp.status_code == expected_status


def test_import_file_too_large_and_missing_dataset(client: TestClient) -> None:
    ds_id = _create_dataset(client)

    client.app.dependency_overrides[get_settings] = lambda: Settings(max_import_bytes=16)
    try:
        resp = client.post(
            f"/api/v1/datasets/{ds_id}/import",
            files={"file": ("big.jsonl", b'{"input": "this exceeds 16 bytes"}\n', "text/plain")},
        )
    finally:
        client.app.dependency_overrides.pop(get_settings, None)

    assert resp.status_code == 413

    missing = client.post(
        f"/api/v1/datasets/{uuid.uuid4()}/import",
        files={"file": ("ok.csv", b"input\nhi\n", "text/csv")},
    )
    assert missing.status_code == 404
