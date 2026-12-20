# Deploying EvalForge on Azure Free Tier

This guide covers deploying EvalForge at **zero or near-zero cost** using Azure's free grant and free-tier managed backing services. All LLM requests continue to flow through your existing OpenAI-compatible **LLM Gateway** (`LLM_GATEWAY_BASE_URL`).

> **Note on free-tier limits:** Azure offers a monthly free grant on **Azure Container Apps** (180,000 vCPU-seconds, 360,000 GiB-seconds, and 2M HTTP requests/month — always free). Managed PostgreSQL and Redis free offers vary by subscription type (Azure for Students, 12-month free trial, or third-party free tiers). Always confirm current quotas in the Azure Portal and set a budget alert.

## Architecture Options

| Option | Compute | PostgreSQL | Redis | Async Worker | Best For |
| --- | --- | --- | --- | --- | --- |
| **A (Recommended)** | Azure Container Apps (Consumption, scales to 0) | Neon / Supabase Free Tier **or** Azure Postgres Flexible Server (12-mo free B1ms) | Upstash Redis Free Tier | Separate Container App running Celery | Full EvalForge features with scale-to-zero cost |
| **B (Demo only)** | Azure App Service F1 Free (Linux) | Same as above | Not needed (`CELERY_TASK_ALWAYS_EAGER=true`) | Runs inline in API request | Quick single-app demo without background worker |

---

## Option A: Azure Container Apps (Recommended)

### 1. Prerequisites

- Azure CLI (`az`) installed and signed in (`az login`)
- Docker (or GitHub Actions building and pushing to **GitHub Container Registry**, which is free for public images and avoids paying for Azure Container Registry)
- A free PostgreSQL connection URL (`postgresql+psycopg://...`)
- A free Redis URL (`rediss://...` for TLS Upstash or `redis://...`)
- Your existing LLM Gateway URL and API key

### 2. Build & Push the Image to GHCR (Free)

```bash
export IMAGE=ghcr.io/<your-github-username>/evalforge:latest
docker build -t "$IMAGE" .
echo "$GHCR_TOKEN" | docker login ghcr.io -u <your-github-username> --password-stdin
docker push "$IMAGE"
```

### 3. Provision Azure Container Apps Environment

```bash
export RG=evalforge-rg
export LOCATION=eastus
export ENV_NAME=evalforge-env

az group create --name "$RG" --location "$LOCATION"
az extension add --name containerapp --upgrade

az containerapp env create \
  --name "$ENV_NAME" \
  --resource-group "$RG" \
  --location "$LOCATION"
```

### 4. Deploy the API Container App (with Auto-Migrations)

```bash
az containerapp create \
  --name evalforge-api \
  --resource-group "$RG" \
  --environment "$ENV_NAME" \
  --image "$IMAGE" \
  --target-port 8000 \
  --ingress external \
  --cpu 0.5 --memory 1.0Gi \
  --min-replicas 0 --max-replicas 2 \
  --secrets \
    database-url="postgresql+psycopg://<user>:<pass>@<host>:5432/<db>?sslmode=require" \
    redis-url="rediss://default:<pass>@<redis-host>:6379/0" \
    gateway-api-key="<your-gateway-api-key>" \
  --env-vars \
    APP_ENV=production \
    LOG_FORMAT=json \
    LOG_LEVEL=INFO \
    PORT=8000 \
    RUN_MIGRATIONS=true \
    DATABASE_URL=secretref:database-url \
    CELERY_BROKER_URL=secretref:redis-url \
    CELERY_RESULT_BACKEND=secretref:redis-url \
    LLM_GATEWAY_BASE_URL="https://<your-gateway-host>/v1" \
    LLM_GATEWAY_API_KEY=secretref:gateway-api-key \
    LLM_GATEWAY_DEFAULT_MODEL="gateway/gpt-4o-mini" \
    LLM_GATEWAY_JUDGE_MODEL="gateway/judge-model" \
    LLM_GATEWAY_EMBEDDING_MODEL="gateway/text-embedding-3-small"
```

### 5. Deploy the Celery Worker Container App

Keep `RUN_MIGRATIONS=false` so the worker never races schema migrations with the API container.

```bash
az containerapp create \
  --name evalforge-worker \
  --resource-group "$RG" \
  --environment "$ENV_NAME" \
  --image "$IMAGE" \
  --cpu 0.5 --memory 1.0Gi \
  --min-replicas 1 --max-replicas 2 \
  --command sh \
  --args -c "celery -A evalforge.celery_app:celery_app worker --loglevel=info --concurrency=4" \
  --secrets \
    database-url="postgresql+psycopg://<user>:<pass>@<host>:5432/<db>?sslmode=require" \
    redis-url="rediss://default:<pass>@<redis-host>:6379/0" \
    gateway-api-key="<your-gateway-api-key>" \
  --env-vars \
    APP_ENV=production \
    LOG_FORMAT=json \
    RUN_MIGRATIONS=false \
    DATABASE_URL=secretref:database-url \
    CELERY_BROKER_URL=secretref:redis-url \
    CELERY_RESULT_BACKEND=secretref:redis-url \
    LLM_GATEWAY_BASE_URL="https://<your-gateway-host>/v1" \
    LLM_GATEWAY_API_KEY=secretref:gateway-api-key \
    LLM_GATEWAY_DEFAULT_MODEL="gateway/gpt-4o-mini"
```

> **Tip to stay strictly inside the free grant:** Stop the worker (`--min-replicas 0`) when you are not running evaluations, or scale `evalforge-worker` up only while executing batch runs.

### 6. Smoke Test & Seed Demo Data

```bash
export APP_URL="https://$(az containerapp show -n evalforge-api -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"

curl -fsS "$APP_URL/health"
curl -fsS "$APP_URL/health/ready"
curl -fsS "$APP_URL/metrics" | head -n 20

# Optional: seed the support-bot demo dataset
az containerapp exec -n evalforge-api -g "$RG" --command "evalforge seed"
```

Open `$APP_URL/dashboard` to view the seeded experiments, trend charts, cost/latency charts, and per-item drill-down.

### 7. Connect the PR GitHub Action

Set these repository variables under **Settings → Secrets and variables → Actions**:

- `EVALFORGE_API_URL`: `$APP_URL`
- `EVALFORGE_EXPERIMENT_ID`: UUID of your experiment
- `EVALFORGE_BASELINE_RUN_ID`: UUID of your accepted baseline run

---

## Option B: Single App Service F1 Free (Demo Only)

If you only want a single web endpoint without a background worker container:

```bash
az appservice plan create --name evalforge-plan --resource-group "$RG" --sku F1 --is-linux
az webapp create --name <unique-app-name> --resource-group "$RG" --plan evalforge-plan \
  --deployment-container-image-name "$IMAGE"
az webapp config appsettings set --name <unique-app-name> --resource-group "$RG" --settings \
  PORT=8000 \
  RUN_MIGRATIONS=true \
  CELERY_TASK_ALWAYS_EAGER=true \
  DATABASE_URL="<postgres-url>" \
  LLM_GATEWAY_BASE_URL="https://<your-gateway-host>/v1" \
  LLM_GATEWAY_API_KEY="<your-gateway-api-key>"
```

Note that F1 has no always-on guarantee and runs tasks inline via `CELERY_TASK_ALWAYS_EAGER=true`, so use Option A for real evaluation runs.

---

## Cost & Operations Guardrails

1. Set a monthly **Azure Cost Management budget alert** (e.g., \$5) on `evalforge-rg`.
2. Rotate `gateway-api-key` and DB credentials via Container Apps secrets (`az containerapp secret set`).
3. Scrape `GET /metrics` from Prometheus or Azure Monitor managed Prometheus, and restrict `/metrics` ingress to your internal network if desired.
4. Logs are emitted as structured JSON (`LOG_FORMAT=json`) with `request_id`, `run_id`, `experiment_id`, `status_code`, and `duration_ms` and appear automatically in **Log Analytics / Container Apps Log Stream**.
