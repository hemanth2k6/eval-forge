# EvalForge

An LLM evaluation platform built with **Python, FastAPI, PostgreSQL, SQLAlchemy, Alembic, and Docker Compose**.

All LLM calls are routed through an external, OpenAI-compatible **LLM Gateway** (`LLM_GATEWAY_BASE_URL`) via a single client wrapper (`evalforge/services/llm_client.py`). No model-provider SDKs or provider-specific code live in this repository.

## Phase 1 Scope

- Project skeleton & environment-driven configuration (`evalforge/config.py`)
- SQLAlchemy 2.0 ORM models (`evalforge/models/`) with native PostgreSQL `UUID`/`JSONB` (and SQLite fallback for local unit tests):
  - `Project`
  - `Dataset`
  - `DatasetItem` (`input`, `expected_output`, `metadata`)
  - `Experiment`
  - `Run`
  - `RunResult` (`output`, `scores`, `latency_ms`, `cost`, `cache_hit`)
- Alembic migrations (`alembic/versions/0001_initial_schema.py`)
- Single OpenAI-compatible LLM Gateway wrapper (`evalforge/services/llm_client.py`)
- REST CRUD APIs for projects, datasets, and dataset items
- Atomic CSV/JSONL dataset import (`POST /api/v1/datasets/{dataset_id}/import`)
- Health & readiness endpoints (`/health`, `/health/ready`)
- Docker Compose setup (`postgres:16-alpine` + `api`)
- `pytest` test suite verifying models, migrations, CRUD APIs, import edge cases, and the LLM Gateway wrapper

> Experiment/Run execution, evaluators, and dashboards are planned for Phase 2.

## Quickstart (Docker Compose)

1. Copy the example environment file and configure your existing LLM Gateway URL:

   ```bash
   cp .env.example .env
   ```

2. Start PostgreSQL and the EvalForge API (migrations run automatically on container startup):

   ```bash
   docker compose up --build
   ```

3. Open interactive API docs at `http://localhost:8000/docs`.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Apply migrations to PostgreSQL configured in DATABASE_URL
alembic upgrade head

# Run the API server
uvicorn evalforge.main:app --reload
```

## API Overview

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Process liveness check |
| `GET` | `/health/ready` | Database readiness check |
| `POST` | `/api/v1/projects` | Create project |
| `GET` | `/api/v1/projects` | List projects (`limit`, `offset`) |
| `GET` | `/api/v1/projects/{project_id}` | Get project |
| `PATCH` | `/api/v1/projects/{project_id}` | Update project |
| `DELETE` | `/api/v1/projects/{project_id}` | Delete project (cascades) |
| `POST` | `/api/v1/datasets` | Create dataset |
| `GET` | `/api/v1/datasets` | List datasets (`project_id`, `limit`, `offset`) |
| `GET` | `/api/v1/datasets/{dataset_id}` | Get dataset with `item_count` |
| `PATCH` | `/api/v1/datasets/{dataset_id}` | Update dataset |
| `DELETE` | `/api/v1/datasets/{dataset_id}` | Delete dataset (cascades) |
| `POST` | `/api/v1/datasets/{dataset_id}/items` | Create dataset item |
| `GET` | `/api/v1/datasets/{dataset_id}/items` | List dataset items (`limit`, `offset`) |
| `GET` | `/api/v1/datasets/{dataset_id}/items/{item_id}` | Get dataset item |
| `PATCH` | `/api/v1/datasets/{dataset_id}/items/{item_id}` | Update dataset item |
| `DELETE` | `/api/v1/datasets/{dataset_id}/items/{item_id}` | Delete dataset item |
| `POST` | `/api/v1/datasets/{dataset_id}/import` | Bulk-import CSV or JSONL (`format=auto\|csv\|jsonl`) |

### Import Format Notes

- **CSV**: Must include an `input` header column. `expected_output` is optional. `metadata` (if present) must be a JSON object string. Extra columns are stored under `metadata` without overriding explicit `metadata` keys.
- **JSONL / NDJSON**: Each non-blank line must be a JSON object containing a non-null `input` field. `expected_output` and `metadata` (object) are optional. Extra top-level fields are stored under `metadata` without overriding explicit `metadata` keys.
- Imports are **atomic**: any row validation error rolls back the entire file and returns HTTP `422` with per-row error details.

## Running Tests

By default, tests run against isolated temporary SQLite databases migrated via Alembic:

```bash
pytest
```

To run the same suite against a live PostgreSQL instance:

```bash
TEST_DATABASE_URL=postgresql+psycopg://evalforge:evalforge@localhost:5432/evalforge_test pytest
```
