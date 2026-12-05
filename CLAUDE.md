# Project context for Claude

Flood Early Warning for Sindh and Punjab — MLOps course project. Phase 1 (DVC pipeline,
MLflow on DagsHub, registered model) is complete. Phase 2 (serving, containers, CI/CD,
cloud deployment, monitoring, report) is implemented and tested locally; what remains is
listed under "Status" below. Read README.md for the full user-facing documentation.

## Phase 1 in one paragraph
Classifies whether GloFAS v4 discharge exceeds the 2-year return-period threshold 3–7 days
ahead for four Indus reaches (indus_taunsa, indus_guddu, indus_sukkur, indus_kotri), daily
2010–2022. DVC stages: thresholds → ingest → validate → features → train → evaluate →
register → bundle. Split: train ≤2014, validation ≤2021, test 2022. Registered model
`sindh-punjab-flood-warning` v1 (Staging) = random forest wrapped in ThresholdClassifier,
decision threshold 0.40. Test F1: RF 0.40, persistence baseline 0.444, LR 0.092.
MLflow: https://dagshub.com/Muzammil-Aleem/sindh-punjab-flood-warning.mlflow

## Phase 2 layout
- `flood/inference.py` — online features (parity with `flood/features.py` is tested), `Predictor`, model loading (MODEL_SOURCE auto/registry/local, MODEL_URI, MODEL_PATH).
- `flood/bundle.py` — DVC `bundle` stage → `serving/reference.json` + `serving/history.parquet` (git-tracked, `cache: false`): feature list, thresholds, PSI drift profile, 2021-12-02→2022-12-31 archive.
- `flood/api.py` — FastAPI: `/health`, `/predict`, `/model`, `/reaches`, `/reaches/{id}/history`, `/monitoring/drift`, `/metrics`; JSON logs.
- `flood/monitoring.py` — Prometheus metrics, PSI drift monitor, `RetrainTrigger` (GitHub `repository_dispatch` event `drift-detected`, cooldown).
- `ui/app.py` — Streamlit dashboard (API_URL env).
- `Dockerfile`, `docker-compose.yml` (api :8000, ui :8501, prometheus :9090, grafana :3000), `monitoring/` (Prometheus config + alerts, Grafana provisioning + dashboard).
- `.github/workflows/ci-cd.yml` (ruff → pytest → build + smoke test image → push GHCR → Render deploy hooks on main), `.github/workflows/retrain.yml` (dispatch / drift / monthly cron → dvc repro → push → redeploy).
- `render.yaml` — Render Blueprint, two free Docker services (API, UI), autoDeploy off.
- `scripts/traffic.py` (load + drift traffic), `scripts/architecture.py` (→ docs/architecture.png/svg), `scripts/phase2_evidence.py` (Playwright screenshots → submission/phase2/evidence/), `scripts/phase2_report.py` (4-page PDF → submission/phase2/Phase2_Report.pdf), `scripts/package.py` (zip).
- Tests: `tests/test_serving.py` (14) + Phase 1 tests; 68 pass.

## Setup on a new machine
1. `git clone` the repo, then copy `.env` over **out of band** (it holds DagsHub/MLflow, CDS/EWDS and GitHub tokens and is gitignored — never commit it).
2. `make install` (bootstraps uv + Python 3.11.14 into `.venv`).
3. `make configure` (writes DagsHub DVC credentials from `.env` into `.dvc/config.local`), then `.venv/bin/dvc pull` to restore `data/` and `models/`.
4. `make test`, `make lint`, `.venv/bin/dvc status` should all be clean.
Run DVC with `export PATH=$PWD/.venv/bin:$PATH` (stages call `python`). Do not change `requirements.lock`; it would invalidate the DVC stages. Serving deps live in `requirements-serve.lock`.

## Status / remaining work (as of 2026-12-05)
- [ ] Docker Desktop on this machine → `make up`, `make traffic`, check Grafana (localhost:3000) and Prometheus alerts.
- [ ] Repo public on GitHub (needed for the assignment and for anonymous CI screenshots).
- [ ] GitHub secrets: MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD, RENDER_API_DEPLOY_HOOK, RENDER_UI_DEPLOY_HOOK (optional CDSAPI_KEY, EWDS_API_KEY, retrain token). Variables: LIVE_API_URL, LIVE_UI_URL.
- [ ] Render: New → Blueprint from render.yaml; set MLflow creds on API, API_URL on UI, optional RETRAIN_GITHUB_TOKEN.
- [ ] Put the live URLs in README (currently placeholders `flood-warning-api.onrender.com` / `flood-warning-ui.onrender.com`) and in `.env` as LIVE_API_URL / LIVE_UI_URL.
- [ ] Group names + roll numbers → `submission/group.json`, then `make report` (evidence + PDF) and `make package GROUP=<roll numbers>` → `submission/<GROUP>_Phase2.zip`.
- [ ] Check the PDF: no red placeholder boxes means every screenshot was captured.

## Rules
- Never commit `.env`, `data/`, `models/`, `.dvc/config.local`, or `submission/`.
- Ask before pushing, changing repo visibility, or other outward-facing actions.
