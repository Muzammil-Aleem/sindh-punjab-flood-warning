# Flood Early Warning for Sindh and Punjab

This project looks at flood risk along four Indus river reaches: Taunsa, Guddu, Sukkur and Kotri. It combines daily river discharge, rainfall, temperature and soil moisture to predict whether discharge will exceed a GloFAS two-year return-period threshold three to seven days ahead.

Phase 1 covers data collection, validation, feature engineering, model training, evaluation and registration. The pipeline runs locally, while DagsHub stores the DVC data versions and MLflow experiments. Phase 2 serves the registered model through a FastAPI service and a Streamlit dashboard. Both are containerized, released by GitHub Actions to Render and monitored with Prometheus, Grafana and an input-drift check that can trigger retraining.

![Architecture](docs/architecture.png)

**Live service:** API `https://flood-warning-api.onrender.com/docs` · dashboard `https://flood-warning-ui.onrender.com`. The URLs are confirmed once the Render services are created, and free instances take about 30 s to wake.

## Data

The dataset covers 2010–2022 and contains 18,992 reach-day records.

| Source | What we use | How it is collected |
| --- | --- | --- |
| GloFAS v4 | Daily discharge and two-year return-period thresholds | Copernicus GRIB downloads and the official ECMWF threshold file |
| CHIRPS | Daily rainfall | ClimateSERV point requests |
| ERA5 | Temperature and topsoil moisture | Open-Meteo historical API, with ERA5 selected explicitly and elevation downscaling disabled |

The direct Copernicus ERA5 download adapter is also available through `era5_provider: cds` in `params.yaml`. The default uses the point archive to avoid downloading large hourly grids for four locations.

Before training, validation checks the schema, daily coverage, duplicate records, nulls, physical ranges and threshold provenance. Point observations and processed datasets are versioned in DVC. Downloaded GRIB archives stay in a reusable local cache, and their checksums are recorded in the source manifest.

## Setup

You need Git, Make and a working `python3` installation to bootstrap the environment. The Makefile installs the project's pinned Python 3.11.14 environment and dependencies.

```bash
git clone https://github.com/Muzammil-Aleem/sindh-punjab-flood-warning.git
cd sindh-punjab-flood-warning
make install
cp .env.example .env
```

Fill in `.env` with your own credentials. The existing private project requires collaborator access.

```dotenv
CDSAPI_KEY=your_copernicus_cds_key
EWDS_API_KEY=your_copernicus_ewds_key
MLFLOW_TRACKING_URI=https://dagshub.com/Muzammil-Aleem/sindh-punjab-flood-warning.mlflow
MLFLOW_TRACKING_USERNAME=your_dagshub_username
MLFLOW_TRACKING_PASSWORD=your_dagshub_token
DVC_REMOTE_URL=https://dagshub.com/Muzammil-Aleem/sindh-punjab-flood-warning.dvc
```

Accept the relevant Copernicus dataset licences before making downloads. `GITHUB_TOKEN` and `DAGSHUB_TOKEN` are used by the repository setup and publishing scripts; they are not needed for normal training when tracking and storage are already configured. Keep `.env` out of Git.

```bash
make configure
make check
make run
```

`make configure` saves DVC authentication in the ignored `.dvc/config.local` file. `make run` calls `dvc repro` and runs the stages that need updating. A first download can take a while because Copernicus requests are queued. Completed downloads are cached, and interrupted Copernicus requests retain their job IDs so they can be resumed.

To restore existing versioned outputs instead of downloading and training again:

```bash
.venv/bin/dvc pull
make run
```

MLflow remains a remote service, so training, evaluation and registration need network access and valid tracking credentials.

## Pipeline and models

The stages in `dvc.yaml` are `thresholds`, `ingest`, `validate`, `features`, `train`, `evaluate`, `register` and `bundle` (serving assets).

Features include lags, rolling discharge and rainfall sums, discharge changes and seasonality. Training uses 2010–2014, validation uses 2015–2021, and 2022 is held out for testing. Targets crossing split boundaries are removed. Scaling is fitted on training data, and decision thresholds are selected on validation F1.

The current comparison includes a persistence baseline, logistic regression and random forest. The two trained classifiers use class weights. The pipeline also exports 30-day sequence windows for the later LSTM and Transformer work; those models have not been trained in this milestone.

Each MLflow run logs parameters, metrics, model artifacts, dependency versions and data fingerprints. The trained classifier with the highest validation F1 is registered in Staging, with its selected decision threshold preserved in the saved model.

## Current results

These are the 2022 test results pooled across the five lead times.

| Model | F1 | Precision | Recall | PR-AUC |
| --- | ---: | ---: | ---: | ---: |
| Persistence | 0.4444 | 0.4444 | 0.4444 | 0.2010 |
| Logistic regression | 0.0919 | 0.0499 | 0.5778 | 0.0519 |
| Random forest | 0.4000 | 0.4000 | 0.4000 | 0.3071 |

Random forest was selected on validation F1 and registered as version 1 in Staging. Persistence performed better on test F1. We kept the validation-based selection rather than changing the winner after looking at the test results.

Only Kotri exceeds the fixed threshold in the 2022 data. Reports include results by reach and lead time, and mark PR-AUC as undefined for single-class groups. These labels come from GloFAS reanalysis, not independently observed inundation. The results should be read as a retrospective classification experiment, not evidence that an operational warning system is ready.

## Phase 2: serving, operations and deployment

### Inference API

`flood/api.py` is a FastAPI app. At startup it loads `models:/sindh-punjab-flood-warning/Staging` from the DagsHub MLflow registry. If the registry is unavailable it falls back to `models/random_forest.joblib` (set `MODEL_SOURCE=registry|local|auto`). The decision threshold chosen on validation travels inside the model.

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Probabilities and warnings for lead times of 3–7 days |
| `GET /health` | Liveness and model metadata (503 when no model is loaded) |
| `GET /model` | Registry version, run ID, decision threshold, feature list |
| `GET /reaches`, `GET /reaches/{id}/history` | Reaches, thresholds and the bundled 2022 observation archive |
| `GET /monitoring/drift` | PSI drift report for recent requests against the training data |
| `GET /metrics` | Prometheus metrics |

A forecast can be issued from the bundled archive or from your own observations, which must cover at least 31 consecutive days ending on the issue date:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"reach_id": "indus_kotri", "date": "2022-08-25"}'

curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"reach_id": "indus_kotri", "observations": [{"date": "2022-07-01", "discharge": 9100.5,
       "rainfall": 2.1, "temperature": 305.2, "soil_moisture": 0.31}, ...]}'
```

`flood/inference.py` rebuilds the training features for the final day of the history window. `tests/test_serving.py` checks them against `flood.features.engineer`, and on the real 2022 data the two match exactly. The DVC `bundle` stage writes the serving assets to `serving/`, which is committed to Git: the drift reference profile, the thresholds and the 2022 archive. The image therefore needs only the model from the registry.

### Running the full stack

```bash
make up        # docker compose up --build -d
make traffic   # replay 300 requests from the 2022 archive (a few invalid on purpose)
make down
```

| Service | URL |
| --- | --- |
| API (Swagger) | http://localhost:8000/docs |
| Streamlit UI | http://localhost:8501 |
| Prometheus | http://localhost:9090 |
| Grafana (anonymous view; admin/admin) | http://localhost:3000 |

The API loads the registry model when `MLFLOW_TRACKING_*` is set in `.env`; otherwise it uses `./models`, which `dvc pull` restores. Without Docker, run `make serve` and `make ui`.

### Monitoring, drift and retraining

- **Metrics** (`flood/monitoring.py`): request counts by endpoint and status, latency histograms, unhandled exceptions, forecasts by reach, lead time and warning, the predicted-probability distribution, a model-loaded gauge, model info, feature PSI, drift share and retraining triggers.
- **Logs:** one JSON line per request and per prediction on stdout. Predictions and their features are also appended to `PREDICTION_LOG_PATH`.
- **Grafana:** a provisioned *Flood Warning API* dashboard (`monitoring/grafana/dashboards/`).
- **Prometheus alerts** (`monitoring/alerts.yml`): API down, model not loaded, more than 5% server errors, p95 `/predict` latency above 500 ms, input drift.
- **Drift:** the API keeps the last 500 issue days. Every 25 forecasts, once at least 50 are available, it computes PSI for discharge, rainfall, temperature, soil moisture, rolling sums and discharge change against training quantile bins. If at least half the features exceed PSI 0.2, it sends a `drift-detected` `repository_dispatch` to GitHub, at most once every 24 hours. All thresholds are configurable through `DRIFT_*` environment variables.
- **Retraining** (`.github/workflows/retrain.yml`): runs on drift dispatch, monthly or manually. It pulls the DVC data, force-runs `train → evaluate → register → bundle` (or the whole pipeline, including re-ingestion, when requested), pushes the outputs to DagsHub, commits `dvc.lock` and `serving/`, then redeploys Render so the API loads the new Staging version.

### CI/CD

`.github/workflows/ci-cd.yml` runs on every push and pull request:

1. `ruff` lint and `pytest` run in parallel.
2. The image is built, started and smoke-tested on `/health`, `/predict` and `/metrics`.
3. On push, the image is pushed to GHCR as `ghcr.io/muzammil-aleem/sindh-punjab-flood-warning:<sha>` (and `:latest` on main).
4. On main, the Render deploy hooks are called and the workflow waits for the live API to report healthy.

Repository settings (Settings → Secrets and variables → Actions):

| Name | Kind | Used by |
| --- | --- | --- |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | secret | image smoke test with the real model, retraining, DVC |
| `RENDER_API_DEPLOY_HOOK`, `RENDER_UI_DEPLOY_HOOK` | secret | deploy and redeploy after retraining |
| `CDSAPI_KEY`, `EWDS_API_KEY` | secret | full-pipeline retraining only |
| `LIVE_API_URL`, `LIVE_UI_URL` | variable | post-deploy health check, environment link |

Without these values, CI still lints, tests and builds. The smoke test then only checks that the service starts and reports unavailable, and the deploy step is skipped.

### Deploying to Render

1. In Render, choose **New → Blueprint**, connect this GitHub repository and apply `render.yaml`. This creates `flood-warning-api` and `flood-warning-ui`: free Docker web services in Singapore with auto-deploy off.
2. On the API service, set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` (your DagsHub user and token). Optionally set `RETRAIN_GITHUB_TOKEN`, a fine-grained token with *Contents: write* on this repository, which lets drift dispatch retraining.
3. On the UI service, set `API_URL` to the API's public URL.
4. Copy each service's **Deploy Hook** (Settings) into the GitHub secrets above. From then on, every push to main that passes CI is deployed.

### Phase 2 report and submission

```bash
make diagram                       # docs/architecture.png and .svg
make report                        # screenshots (scripts/phase2_evidence.py) + 4-page PDF
make package GROUP=<roll numbers>  # submission/<roll numbers>_Phase2.zip
```

The report generator reads `LIVE_API_URL` and `LIVE_UI_URL` from `.env`, and reads group members from the optional `submission/group.json` (`{"members": [{"name": "...", "roll": "..."}]}`). The zip contains the Git-tracked project plus the report, diagram and screenshots. It excludes raw data, model weights, `.git`, virtual environments and caches.

## Repository layout

```text
flood/                    Pipeline stages, plus api.py, inference.py, monitoring.py, bundle.py
ui/                       Streamlit dashboard
serving/                  DVC-generated serving bundle (drift reference, 2022 archive)
tests/                    Validation, feature, model, pipeline, API and drift tests
monitoring/               Prometheus config and alerts, Grafana provisioning and dashboard
.github/workflows/        CI/CD and retraining workflows
scripts/                  Setup, publishing, diagram, report, evidence and packaging scripts
docs/                     Architecture diagram
Dockerfile                API/UI image (the UI overrides the command)
docker-compose.yml        API, UI, Prometheus and Grafana
render.yaml               Render Blueprint
params.yaml               Sources, reaches, dates, features and model settings
dvc.yaml                  Pipeline stages
dvc.lock                  Versioned stage inputs and outputs
requirements.lock         Pinned pipeline dependencies
requirements-serve.lock   Pinned API/UI image dependencies
requirements-evidence.txt Optional screenshot and Word document tools
```

Running the pipeline creates `data/`, `models/` and `reports/`. These are excluded from Git; the pipeline's versioned outputs are stored through DVC.

## Useful commands

```bash
make test          # Run the tests
make lint          # Check Python source formatting rules
make dag           # Display the DVC dependency graph
make push          # Upload DVC outputs to the configured remote
make evidence      # Capture experiment, registry and pipeline screenshots
make submission    # Generate the four-page PDF
make document      # Generate the editable Word document
make up            # Start API, UI, Prometheus and Grafana in Docker
make serve / ui    # Run the API / UI without Docker
make traffic       # Send sample forecast traffic to the API
make bundle        # Rebuild the serving bundle (DVC stage)
```

Document generation uses the local reports and evidence files. `make evidence` needs remote MLflow access and installs its browser tools separately from the training environment. Generated documents stay in the ignored local `submission/` folder. Fill in the group names and roll numbers in the Word document before exporting the final submission PDF.

[DagsHub project](https://dagshub.com/Muzammil-Aleem/sindh-punjab-flood-warning) · [MLflow tracking server](https://dagshub.com/Muzammil-Aleem/sindh-punjab-flood-warning.mlflow)
