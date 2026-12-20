# EvalForge

An LLM evaluation platform built with **Python, FastAPI, PostgreSQL, Redis, Celery, SQLAlchemy, Alembic, and Docker Compose**.

All LLM calls are routed through an external, OpenAI-compatible **LLM Gateway** (`LLM_GATEWAY_BASE_URL`) via a single client wrapper (`evalforge/services/llm_client.py`). No model-provider SDKs or provider-specific code live in this repository.

## Implemented Scope

### Phase 1
- Project skeleton & environment-driven configuration (`evalforge/config.py`)
- SQLAlchemy 2.0 ORM models (`evalforge/models/`) with native PostgreSQL `UUID`/`JSONB` (and SQLite fallback for local unit tests)
- Alembic migrations (`alembic/versions/`)
- Single OpenAI-compatible LLM Gateway wrapper (`evalforge/services/llm_client.py`)
- CRUD APIs for projects, datasets, and dataset items
- Atomic CSV/JSONL dataset import (`POST /api/v1/datasets/{dataset_id}/import`)
- Health & readiness endpoints (`/health`, `/health/ready`)

### Phase 2
- Experiments (`dataset + prompt_template + model + params`) with safe `{{variable}}` syntax validation and rendering (`evalforge/services/prompt_template.py`)
- Celery + Redis experiment runner (`evalforge/celery_app.py`, `evalforge/tasks/experiment_tasks.py`, `evalforge/services/experiment_runner.py`) fanning out one task per dataset item
- Bounded concurrency via an expiring Redis sorted-set lease semaphore (`evalforge/services/concurrency.py`)
- Retries with exponential backoff + jitter for transient gateway/concurrency errors (non-retryable errors fail immediately)
- Stores output, latency, token usage, token cost, and cache-hit flag from gateway response headers
- Idempotent run creation (`idempotency_key` body or `Idempotency-Key` header) and idempotent per-item task claims
- Crash-resumable runs (`POST /api/v1/runs/{run_id}/resume`) recovering stale `running` leases and unfinished/failed items without re-running completed ones
- Run status, live progress, and result listing APIs
- Docker Compose updated with `redis` and `worker` services

### Phase 3
- Pluggable metric interface and registry (`evalforge/metrics/base.py`, `evalforge/metrics/registry.py`)
- Deterministic metrics: `exact_match`, `regex`, `json_schema`, `contains`, `not_contains`, `rouge_l`, `bleu_lite`, and gateway-backed `embedding_similarity`
- LLM-as-judge metrics routed through the gateway (`evalforge/metrics/judges.py`), enforcing `judge_model != tested_model`:
  - `llm_rubric_judge`: structured JSON verdict with normalized score and reason
  - `llm_pairwise_judge`: A-vs-B comparison with position-swap to detect/mitigate position bias
- Judge reliability check (`evalforge/metrics/reliability.py`) measuring agreement across repeated judge runs
- Per-item scores and reasons persisted in `run_results.scores` with aggregate summaries in `runs.summary["metrics"]`

### Phase 4
- Baseline-vs-candidate run comparison (`evalforge/services/run_comparison.py`) reporting per-metric means, deltas, p50/p95 latency, total cost, cache-hit rates, and regressed items
- Paired statistical significance testing (`evalforge/services/stats.py`): paired bootstrap (with CI) and Wilcoxon signed-rank test (exact for small samples, tie-corrected normal approx for larger samples)
- Configurable per-project pass/fail thresholds (`projects.thresholds`, migration `0003_project_thresholds`)
- `GET/POST /api/v1/compare` API and `evalforge compare <baseline> <candidate>` CLI (exits non-zero on regression)

### Phase 5
- Reusable composite GitHub Action (`.github/actions/evalforge-pr-eval/`) and PR workflow (`.github/workflows/eval-on-pr.yml`) triggered on `prompts/**` changes, overriding the run prompt template, upserting a Markdown comparison table comment on the PR, and failing the check on regression
- Self-contained web dashboard served at `/dashboard` (`evalforge/static/dashboard/`) with experiments list, SVG score trend chart over time, cost and p50/p95 latency charts, and run detail with expandable per-item drill-down
- Idempotent support-bot Q&A demo seed (`evalforge/seed.py`, `evalforge seed`) with 12 items and 4 historical runs

## Quickstart (Docker Compose)

1. Copy the example environment file and configure your existing LLM Gateway URL:

   ```bash
   cp .env.example .env
   ```

2. Start PostgreSQL, Redis, the API server, and the Celery worker:

   ```bash
   docker compose up --build
   ```

3. Open interactive API docs at `http://localhost:8000/docs`.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

alembic upgrade head
uvicorn evalforge.main:app --reload
celery -A evalforge.celery_app:celery_app worker --loglevel=info --concurrency=8
```

## API Overview

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Process liveness check |
| `GET` | `/health/ready` | Database readiness check |
| `POST/GET/PATCH/DELETE` | `/api/v1/projects[/{project_id}]` | Project CRUD |
| `POST/GET/PATCH/DELETE` | `/api/v1/datasets[/{dataset_id}]` | Dataset CRUD |
| `POST/GET/PATCH/DELETE` | `/api/v1/datasets/{dataset_id}/items[/{item_id}]` | Dataset item CRUD |
| `POST` | `/api/v1/datasets/{dataset_id}/import` | Atomic CSV/JSONL import |
| `POST/GET/PATCH/DELETE` | `/api/v1/experiments[/{experiment_id}]` | Experiment CRUD |
| `POST` | `/api/v1/experiments/{experiment_id}/runs` | Start a run (supports `Idempotency-Key`) |
| `GET` | `/api/v1/runs` | List runs (`experiment_id`, `status`) |
| `GET` | `/api/v1/runs/{run_id}` | Get run details |
| `GET` | `/api/v1/runs/{run_id}/progress` | Live progress & latency/cost/cache metrics |
| `GET` | `/api/v1/runs/{run_id}/results` | List per-item run results (`status`) |
| `POST` | `/api/v1/runs/{run_id}/resume` | Resume stalled/interrupted/failed run |
| `GET` | `/api/v1/metrics` | List registered metrics (`kind`) |
| `POST` | `/api/v1/runs/{run_id}/evaluate` | Score a run and store per-item scores & reasons |
| `POST` | `/api/v1/runs/compare` | Pairwise A-vs-B comparison with position-swap |
| `POST` | `/api/v1/metrics/reliability` | Measure agreement across repeated judge calls |
| `GET/PUT` | `/api/v1/projects/{project_id}/thresholds` | Get/update project regression thresholds |
| `GET/POST` | `/api/v1/compare` | Compare baseline vs candidate runs |
| `GET` | `/dashboard` | Web dashboard UI |
| `GET` | `/api/v1/dashboard/experiments` | Dashboard experiments overview |
| `GET` | `/api/v1/dashboard/experiments/{experiment_id}/trends` | Score/cost/latency trend series |
| `GET` | `/api/v1/dashboard/runs/{run_id}` | Run detail with per-item drill-down |

## Demo Seed & Dashboard

```bash
evalforge seed
uvicorn evalforge.main:app --reload
# Open http://localhost:8000/dashboard
```

## CLI

```bash
# Compare via direct DB connection (uses DATABASE_URL)
evalforge compare <baseline_run_id> <candidate_run_id>

# Compare via API with Wilcoxon test and JSON output
evalforge compare <baseline_run_id> <candidate_run_id> \
  --api-url http://localhost:8000 \
  --method wilcoxon \
  --json
```

Exit codes: `0` pass, `1` regression/threshold failure, `2` error.

## Run Finalization Semantics

- If all dataset items succeed (or dataset is empty), the run ends as `completed`.
- If some items succeed and some fail, the run ends as `completed` with failure counts reported in `progress` / `summary` / `error_message`.
- If `total_items > 0` and all items fail, the run ends as `failed`.

## Running Tests

```bash
pytest
```

To run against PostgreSQL:

```bash
TEST_DATABASE_URL=postgresql+psycopg://evalforge:evalforge@localhost:5432/evalforge_test pytest
```
