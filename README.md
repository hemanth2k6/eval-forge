# EvalForge

An end-to-end **LLM evaluation platform** built with **Python, FastAPI, PostgreSQL, Redis, Celery, SQLAlchemy, Alembic, and Docker Compose**.

EvalForge treats prompt and model changes like software changes: run reproducible experiments across versioned datasets, score outputs with deterministic checks and bias-mitigated LLM judges, detect statistically significant regressions against project thresholds, gate pull requests automatically, and inspect trends, cost, latency, and per-item verdicts in a built-in dashboard.

All LLM and embedding calls route through your existing OpenAI-compatible **LLM Gateway** (`LLM_GATEWAY_BASE_URL`) via a single client wrapper (`evalforge/services/llm_client.py`). **No provider SDKs or provider-specific code live in this repository.**

---

## Demo

![EvalForge Demo](docs/demo.gif)

---

## Architecture

```mermaid
flowchart LR
    Dev["Developer / Pull Request"] --> GHA["GitHub Action<br/>(evalforge-pr-eval)"]
    Dev --> CLI["CLI<br/>evalforge compare / seed"]
    Dev --> UI["Web Dashboard<br/>/dashboard"]

    GHA -->|"REST API"| API["FastAPI API<br/>(structured JSON logs + /metrics)"]
    CLI -->|"HTTP or direct DB"| API
    UI -->|"JSON API"| API

    API --> PG[("PostgreSQL<br/>(projects, datasets, items,<br/>experiments, runs, run_results)")]
    API -->|"enqueue 1 task / item"| Redis[("Redis<br/>(Celery broker +<br/>lease semaphore)")]

    Redis --> Worker["Celery Worker<br/>(bounded concurrency,<br/>backoff retries, acks_late)"]
    Worker --> PG
    Worker -->|"OpenAI-compatible HTTP<br/>(model, params, headers)"| GW["External LLM Gateway<br/>(caching, routing, cost headers)"]
    API -->|"judge & embedding calls<br/>(judge != tested model)"| GW
    GW --> Providers["Upstream LLM Providers"]

    Prom["Prometheus / Log Analytics"] -->|"scrape /metrics & logs"| API
```

---

## Key Features

- **Datasets & Import**: Project-scoped datasets with atomic CSV/JSONL bulk import (UTF-8/BOM handling, quoted fields, extra metadata preservation, strict row validation with per-row error reporting).
- **Distributed Experiment Runner**: An `Experiment = dataset + prompt_template ({{variables}}) + model + params`. Starting a run snapshots items and fans out one Celery task per item over Redis, enforces bounded concurrency with an expiring Redis sorted-set lease semaphore, retries transient failures with exponential backoff + jitter, and records output, latency, token usage, token cost, and cache-hit flags from gateway response headers.
- **Idempotency & Crash Recovery**: Idempotent run creation (`Idempotency-Key`), atomic conditional claims preventing duplicate LLM calls on redelivered tasks, `task_acks_late` + `task_reject_on_worker_lost`, and `POST /api/v1/runs/{run_id}/resume` to reclaim stalled leases without re-running completed items.
- **Pluggable Metric Registry**:
  - Deterministic: `exact_match`, `regex`, `json_schema` (Draft 2020-12), `contains`, `not_contains`, `rouge_l`, `bleu_lite`, and gateway-backed `embedding_similarity`.
  - LLM-as-Judge: `llm_rubric_judge` (structured JSON score + reason + criteria) and `llm_pairwise_judge` (A-vs-B comparison with AB/BA position swap), both enforcing `judge_model != tested_model`.
  - Judge Reliability: `POST /api/v1/metrics/reliability` measures agreement across repeated judge runs (exact/within-tolerance agreement, std-dev, MAD, majority winner agreement, position-swap consistency).
- **Statistical Comparison & CI Gate**: Baseline-vs-candidate comparisons with per-metric means, `p50`/`p95` latency, total cost, cache-hit rates, worst-first regressed items, paired bootstrap or Wilcoxon signed-rank significance tests, and configurable per-project thresholds (`max_drop`, `max_drop_pct`, `min_score`, latency/cost caps).
- **GitHub Action & Dashboard**: Reusable composite PR action (`.github/actions/evalforge-pr-eval/`) triggered on `prompts/**` changes that comments a comparison table and fails on regression, plus a zero-build-step dashboard at `/dashboard` with score trends, cost/latency charts, and per-item drill-down.
- **Observability**: Structured JSON logs with `X-Request-ID` correlation (`LOG_FORMAT=json`) and a Prometheus text-format `/metrics` endpoint.

---

## Quickstart (Docker Compose)

1. Configure environment variables (point `LLM_GATEWAY_BASE_URL` at your existing gateway):

   ```bash
   cp .env.example .env
   ```

2. Start PostgreSQL, Redis, the API (runs Alembic migrations automatically), and the Celery worker:

   ```bash
   docker compose up --build
   ```

3. Seed the demo support-bot Q&A dataset (12 items, 4 historical runs):

   ```bash
   docker compose exec api evalforge seed
   ```

4. Open the dashboard at `http://localhost:8000/dashboard` (OpenAPI docs at `http://localhost:8000/docs`, Prometheus metrics at `http://localhost:8000/metrics`).

### Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

alembic upgrade head
evalforge seed
uvicorn evalforge.main:app --reload
celery -A evalforge.celery_app:celery_app worker --loglevel=info --concurrency=8
```

---

## CLI Usage

```bash
# Compare runs via direct DATABASE_URL connection
evalforge compare <baseline_run_id> <candidate_run_id>

# Compare via API using Wilcoxon signed-rank test and JSON output
evalforge compare <baseline_run_id> <candidate_run_id> \
  --api-url http://localhost:8000 \
  --method wilcoxon \
  --alpha 0.05 \
  --json

# Override project thresholds from a file
evalforge compare <baseline_run_id> <candidate_run_id> --thresholds-file thresholds.json

# Idempotently seed the support-bot demo dataset
evalforge seed
```

Exit codes for `evalforge compare`: `0` pass, `1` regression or threshold failure, `2` error.

---

## GitHub Action (PR Prompt Gate)

The reusable composite action lives at `.github/actions/evalforge-pr-eval/action.yml` with an example workflow at `.github/workflows/eval-on-pr.yml` triggered when PRs touch `prompts/**`.

Configure these repository variables under **Settings → Secrets and variables → Actions**:

- `EVALFORGE_API_URL` — deployed EvalForge API base URL
- `EVALFORGE_EXPERIMENT_ID` — target experiment UUID
- `EVALFORGE_BASELINE_RUN_ID` — accepted baseline run UUID

On each matching PR the action runs a candidate evaluation using the PR's prompt file override (without mutating the shared experiment), scores configured metrics, posts/updates a single comparison table comment (`<!-- evalforge-pr-eval -->`), writes a job summary, and fails the check if regression thresholds are breached.

---

## Design Decisions

### 1. Why paired bootstrap (and Wilcoxon signed-rank) instead of raw mean diffs?
- **Variance reduction through pairing:** Evaluating baseline and candidate on the exact same dataset items lets us analyze item-level differences `d_i = candidate_i - baseline_i`, removing item-difficulty variance that would otherwise hide real regressions or inflate noise.
- **No normality assumption:** Evaluation scores are routinely binary (`0`/`1`), skewed, or bounded in `[0, 1]`. Paired bootstrap (two-sided centered null with Phipson-Smyth add-1 p-value correction and percentile CIs) and the Wilcoxon signed-rank test (exact sign-flip distribution for `n <= 12`, tie- and continuity-corrected normal approximation for larger samples) handle bounded and skewed distributions cleanly without requiring SciPy/NumPy.
- **Reproducibility & practical significance:** Bootstrap runs accept a fixed `seed` so CI verdicts never flicker between re-runs. Thresholds combine effect size (`max_drop`, `max_drop_pct`, `min_score`) with statistical significance (`require_significant=true`), so neither tiny noisy drops nor statistically significant but trivial 0.2% fluctuations break merges.

### 2. Why strict judge-model separation (plus position swap)?
- **Eliminating self-preference bias:** Models systematically rate their own outputs higher than competing outputs. `evalforge/metrics/judges.py` enforces `judge_model != tested_model` (case-insensitive) for rubric scoring and checks against **both** candidate models for pairwise comparison, failing fast with HTTP `422` rather than silently falling back.
- **Mitigating position bias:** Pairwise judges evaluate every item twice — `(A, B)` and swapped `(B, A)`. Inconsistent verdicts (e.g., always picking slot 1) are resolved as `tie` and flagged with `position_bias_detected=true`.
- **Measuring judge stability:** `POST /api/v1/metrics/reliability` repeats a judge on the same items to quantify exact/within-tolerance agreement, variance, and swap consistency before trusting a judge rubric as a CI gate.

### 3. How idempotency and crash resumability work
- **Run-level deduplication:** `runs` enforces `UNIQUE(experiment_id, idempotency_key)`. Replaying `POST /api/v1/experiments/{id}/runs` with the same body field or `Idempotency-Key` header returns HTTP `200` with the existing run without dispatching duplicate tasks.
- **Pre-committed item snapshots:** Before enqueueing Celery tasks, all `run_results` rows are committed in `pending` state inside one transaction. If the API or broker crashes mid-dispatch, the run remains safely in `pending` with zero lost items.
- **Exactly-once-ish item execution:** Workers claim each row with a conditional SQL `UPDATE` matching `status IN ('pending', 'failed')` or an expired `locked_at` lease. Already-`completed` items are skipped immediately on duplicate delivery or replay, preventing wasted gateway spend.
- **Crash-safe concurrency & broker durability:** Concurrency permits live in a Redis sorted set with expiring timestamps (atomic Lua prune + acquire), so a killed worker can never permanently leak permits. Celery runs with `task_acks_late=true`, `task_reject_on_worker_lost=true`, and `worker_prefetch_multiplier=1`.
- **Explicit resume:** `POST /api/v1/runs/{id}/resume` resets expired `running` leases (and optionally `failed` rows) back to `pending`, skips `completed` rows, and re-enqueues only unfinished items.

### 4. Why a single OpenAI-compatible gateway wrapper?
Keeping all completions and embeddings behind `LLMGatewayClient` (`evalforge/services/llm_client.py`) keeps provider credentials, routing, retries, caching, and pricing logic out of this repo. EvalForge reads cache-hit and token-cost telemetry directly from gateway response headers (`x-cache-hit`, `x-cost`, `x-token-cost`, etc.) with response-body fallbacks.

---

## Observability

- **Structured logging**: JSON logs (`LOG_FORMAT=json`, `LOG_LEVEL=INFO`) emitted to stdout with `timestamp`, `level`, `logger`, `message`, `service`, `env`, and `request_id` (propagated or generated via `X-Request-ID`), plus structured fields on HTTP requests and run lifecycle events (`run.started`, `run.item_completed`, `run.item_retry`, `run.item_failed`).
- **Prometheus `/metrics`** (`text/plain; version=0.0.4`):
  - `evalforge_http_requests_total{method,path,status}` (low-cardinality route templates)
  - `evalforge_http_request_duration_seconds` (histogram)
  - `evalforge_http_requests_in_flight` (gauge)
  - `evalforge_runs_started_total`, `evalforge_run_items_total{status}`
  - `evalforge_gateway_cache_hits_total`, `evalforge_gateway_cost_usd_total`
  - Live DB gauges: `evalforge_db_projects_total`, `evalforge_db_datasets_total`, `evalforge_db_dataset_items_total`, `evalforge_db_experiments_total`, `evalforge_db_runs_by_status{status}`, `evalforge_db_scrape_ok`

---

## API Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` / `/health/ready` | Liveness and DB readiness probes |
| `GET` | `/metrics` | Prometheus metrics endpoint |
| `GET` | `/dashboard` | Built-in web dashboard UI |
| `POST/GET/PATCH/DELETE` | `/api/v1/projects[/{project_id}]` | Project CRUD |
| `GET/PUT` | `/api/v1/projects/{project_id}/thresholds` | Project regression thresholds |
| `POST/GET/PATCH/DELETE` | `/api/v1/datasets[/{dataset_id}]` | Dataset CRUD |
| `POST/GET/PATCH/DELETE` | `/api/v1/datasets/{dataset_id}/items[/{item_id}]` | Dataset item CRUD |
| `POST` | `/api/v1/datasets/{dataset_id}/import` | Atomic CSV/JSONL bulk import |
| `POST/GET/PATCH/DELETE` | `/api/v1/experiments[/{experiment_id}]` | Experiment CRUD |
| `POST` | `/api/v1/experiments/{experiment_id}/runs` | Start a run (`Idempotency-Key`, optional `prompt_template` override) |
| `GET` | `/api/v1/runs` / `/{run_id}` | List / fetch runs |
| `GET` | `/api/v1/runs/{run_id}/progress` | Live counts, latency, cost, cache-hit rate |
| `GET` | `/api/v1/runs/{run_id}/results` | Per-item outputs, scores, reasons |
| `POST` | `/api/v1/runs/{run_id}/resume` | Resume crashed/stalled/failed run |
| `POST` | `/api/v1/runs/{run_id}/evaluate` | Score completed items with registered metrics |
| `POST` | `/api/v1/runs/compare` | Pairwise A-vs-B LLM judge comparison (position-swap) |
| `GET/POST` | `/api/v1/compare` | Baseline vs candidate statistical comparison |
| `GET` | `/api/v1/metrics` | List registered metrics (`kind` filter) |
| `POST` | `/api/v1/metrics/reliability` | Repeated-run judge agreement check |
| `GET` | `/api/v1/dashboard/experiments` | Dashboard experiments overview |
| `GET` | `/api/v1/dashboard/experiments/{experiment_id}/trends` | Score/cost/latency trend series |
| `GET` | `/api/v1/dashboard/runs/{run_id}` | Run detail with per-item drill-down |

---

## Deployment

See [docs/deploy-azure.md](docs/deploy-azure.md) for a step-by-step **Azure free-tier deployment guide** (Azure Container Apps consumption grant + free PostgreSQL/Redis, GHCR image publishing, scale-to-zero Celery worker, and cost guardrails).

---

## Testing & Linting

```bash
# Run full suite (uses isolated Alembic-migrated SQLite DBs by default)
pytest -v

# Run against live PostgreSQL
TEST_DATABASE_URL=postgresql+psycopg://evalforge:evalforge@localhost:5432/evalforge_test pytest

# Lint
ruff check evalforge tests alembic/versions .github/actions/evalforge-pr-eval/run_eval.py
```
