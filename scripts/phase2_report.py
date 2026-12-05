"""Build the four-page Phase 2 PDF report (submission/phase2/Phase2_Report.pdf).

Inputs: reports/*.json from the DVC pipeline, docs/architecture.png, screenshots
from scripts/phase2_evidence.py and, optionally, submission/group.json:
    {"members": [{"name": "...", "roll": "..."}]}
Links come from .env: LIVE_API_URL, LIVE_UI_URL and MLFLOW_TRACKING_URI.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from matplotlib.backends.backend_pdf import PdfPages

plt.switch_backend("Agg")
ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "submission/phase2/evidence"
NAVY = "#1f3a5f"


def page(title, number):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.955, title, fontsize=16, weight="bold", va="top", color=NAVY)
    fig.text(0.93, 0.025, str(number), fontsize=8, ha="right", color="#555555")
    return fig


def paragraph(fig, text, y, size=8.8, width=112, x=0.07, color="black", weight="normal"):
    lines = []
    for block in text.split("\n"):
        lines.extend(textwrap.wrap(block, width=width) or [""])
    text = fig.text(x, y, "\n".join(lines), va="top", fontsize=size, linespacing=1.45,
                    color=color, weight=weight)
    extent = text.get_window_extent(renderer=fig.canvas.get_renderer())
    return extent.y0 / fig.bbox.height - 0.012


def heading(fig, text, y):
    fig.text(0.07, y, text, fontsize=10.5, weight="bold", color=NAVY, va="top")
    return y - 0.022


def image(fig, name, left, bottom, width, height, caption=None):
    path = EVIDENCE / name if not Path(name).is_absolute() else Path(name)
    axis = fig.add_axes([left, bottom, width, height])
    axis.axis("off")
    if path.is_file():
        axis.imshow(mpimg.imread(path))
    else:
        axis.text(0.5, 0.5, f"[missing screenshot: {path.name}]", ha="center", va="center",
                  fontsize=9, color="#b91c1c", transform=axis.transAxes)
        axis.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#b91c1c",
                                     transform=axis.transAxes))
    if caption:
        fig.text(left + width / 2, bottom - 0.006, caption, ha="center", va="top", fontsize=7.2,
                 color="#444444", style="italic")


def table(fig, rows, header, top, widths, row_height=0.019, size=7.8):
    height = row_height * (len(rows) + 1)
    axis = fig.add_axes([0.07, top - height, 0.86, height])
    axis.axis("off")
    value = axis.table(cellText=rows, colLabels=header, cellLoc="left", colWidths=widths,
                       bbox=[0, 0, 1, 1])
    value.auto_set_font_size(False)
    value.set_fontsize(size)
    for (row, _), cell in value.get_celld().items():
        cell.set_edgecolor("#9ca3af")
        if row == 0:
            cell.set_facecolor("#e5edf6")
            cell.set_text_props(weight="bold")
    return top - height - 0.012


def link(fig, label, url, y):
    fig.text(0.07, y, f"{label}:", fontsize=8.8, weight="bold", va="top")
    fig.text(0.27, y, url or "(not configured)", fontsize=8.8, va="top", color="#1d4ed8",
             url=url or None)
    return y - 0.018


def main():
    load_dotenv(ROOT / ".env")
    evaluation = json.loads((ROOT / "reports/evaluation.json").read_text())
    registry = json.loads((ROOT / "reports/registry.json").read_text())
    validation = json.loads((ROOT / "reports/validation.json").read_text())
    group_file = ROOT / "submission/group.json"
    members = json.loads(group_file.read_text())["members"] if group_file.is_file() else []
    origin = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.strip().removesuffix(".git")
    tracking = os.environ.get("MLFLOW_TRACKING_URI", "").rstrip("/")
    tests = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=ROOT, capture_output=True, text=True,
    ).stdout
    # TEST_COUNT overrides when this machine cannot collect every test (e.g. no
    # ecCodes on Windows); use the count from the CI Tests job.
    test_count = int(os.environ.get("TEST_COUNT")
                     or sum(1 for line in tests.splitlines() if "::" in line))
    destination = ROOT / "submission/phase2/Phase2_Report.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    winner = evaluation["models"][registry["winner"]]["test"]
    persistence = evaluation["models"]["persistence"]["test"]

    with PdfPages(destination) as pdf:
        # Page 1: links, team and project summary
        fig = page("Flood Early Warning for Sindh and Punjab — Phase 2", 1)
        fig.text(0.07, 0.925, "Productionizing the Indus flood classifier: API, containers, "
                 "CI/CD, cloud deployment and monitoring", fontsize=9.5, color="#333333",
                 va="top")
        y = heading(fig, "Links", 0.895)
        y = link(fig, "GitHub repository", origin, y)
        y = link(fig, "DagsHub project", tracking.removesuffix(".mlflow"), y)
        y = link(fig, "MLflow tracking", tracking, y)
        y = link(fig, "Live API (Swagger)", (os.environ.get("LIVE_API_URL", "").rstrip("/")
                                            + "/docs") if os.environ.get("LIVE_API_URL") else "", y)
        y = link(fig, "Live dashboard (UI)", os.environ.get("LIVE_UI_URL", ""), y)
        y = heading(fig, "Group members", y - 0.006)
        rows = [[m["name"], m["roll"]] for m in members] or [["", ""] for _ in range(4)]
        axis = fig.add_axes([0.07, y - 0.018 * (len(rows) + 1), 0.86, 0.018 * (len(rows) + 1)])
        axis.axis("off")
        members_table = axis.table(cellText=rows, colLabels=["Name", "Roll No."],
                                   cellLoc="left", colWidths=[0.7, 0.3], bbox=[0, 0, 1, 1])
        members_table.auto_set_font_size(False)
        members_table.set_fontsize(8)
        y = y - 0.018 * (len(rows) + 1) - 0.02
        y = heading(fig, "Project summary", y)
        y = paragraph(fig,
            "The project forecasts whether daily discharge on four Indus river reaches — Taunsa "
            "(Punjab), Guddu, Sukkur and Kotri (Sindh) — will exceed the GloFAS v4 two-year "
            "return-period flood threshold three to seven days ahead. "
            f"Phase 1 built a reproducible DVC pipeline over {validation['rows']:,} reach-days "
            f"({validation['start']} to {validation['end']}) combining GloFAS discharge, CHIRPS "
            "rainfall and ERA5 temperature and soil moisture. It validates the data, engineers "
            "lag, rolling and seasonal features, trains a persistence baseline, logistic "
            "regression and a random forest with chronological train/validation/test splits, "
            "logs every run to MLflow on DagsHub and registers the validation-selected model.", y)
        y = paragraph(fig,
            f"The registered model is {registry['name']} version {registry['version']} "
            f"({registry['winner'].replace('_', ' ')}, stage {registry['stage']}, decision "
            f"threshold {registry['decision_threshold']:.2f}). On the held-out 2022 season it "
            f"scores F1 {winner['f1']:.2f} and PR-AUC {winner['pr_auc']:.2f}, against "
            f"F1 {persistence['f1']:.2f} for persistence; flood days are rare (0.6% of test "
            "rows) and only Kotri exceeds its threshold in 2022, so results are a retrospective "
            "experiment rather than proof of operational skill.", y)
        y = paragraph(fig,
            "Phase 2 turns this pipeline into a service:\n"
            "•  A FastAPI inference service (POST /predict, GET /health, /metrics, "
            "/monitoring/drift, /reaches, /model) loads the Staging model from the MLflow "
            "registry at start-up. It rebuilds features online with code that is tested to "
            "match the training features exactly, and accepts either an issue date from the "
            "bundled 2022 archive or a client's own 31+ days of observations.\n"
            "•  A Streamlit dashboard shows forecasts, hydrographs against the flood threshold, "
            "CSV upload and the drift report.\n"
            "•  One Dockerfile builds both services; docker compose starts the API, UI, "
            "Prometheus and Grafana with a single command.\n"
            "•  GitHub Actions lints, runs " f"{test_count} pytest tests, builds and smoke-tests "
            "the image, pushes it to GHCR and deploys both services to Render through deploy "
            "hooks.\n"
            "•  Prometheus metrics, structured JSON logs and a PSI drift monitor track service "
            "and model health; sustained input drift dispatches a GitHub Actions retraining "
            "workflow that re-runs the DVC stages, registers a new model version and redeploys.",
            y)
        y = heading(fig, "Phase 1 results on the 2022 hold-out season (all lead times pooled)", y - 0.005)
        rows = [
            [name.replace("_", " ").capitalize() + (" (registered)" if name == registry["winner"]
                                                    else ""),
             *[f"{result['test'][key]:.3f}" for key in ["f1", "precision", "recall", "pr_auc"]],
             f"{result['validation']['f1']:.3f}"]
            for name, result in evaluation["models"].items()
        ]
        table(fig, rows, ["Model", "Test F1", "Precision", "Recall", "PR-AUC", "Validation F1"],
              y, [0.35, 0.13, 0.13, 0.13, 0.13, 0.13])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: architecture
        fig = page("Architecture", 2)
        diagram = ROOT / "docs/architecture.png"
        ratio = mpimg.imread(diagram).shape
        height = 0.86 * ratio[0] / ratio[1] * 8.27 / 11.69
        image(fig, diagram, 0.07, 0.925 - height, 0.86, height)
        y = 0.925 - height - 0.02
        y = paragraph(fig,
            "Data and models. DVC stages (thresholds → ingest → validate → features → train → "
            "evaluate → register → bundle) version every dataset and model in DagsHub storage; "
            "MLflow on DagsHub records parameters, metrics, plots, data fingerprints and the git "
            "commit of every run, and its registry holds the Staging model with its decision "
            "threshold. The new bundle stage exports the training-data reference profile used "
            "for drift detection and the 2022 observation archive into git so that the image is "
            "self-contained apart from the model.", y)
        y = paragraph(fig,
            "Delivery. Every push runs the CI/CD workflow. Images are tagged with the commit SHA "
            "in GHCR; on main, Render deploy hooks rebuild the API and UI services, whose "
            "health checks (/health and /_stcore/health) gate the release. Render auto-deploy is "
            "disabled so that only commits that pass CI are released.", y)
        y = paragraph(fig,
            "Operations. The API exposes Prometheus metrics (request counts, latency histograms, "
            "errors, forecasts by warning, probability distribution, feature PSI, drift status, "
            "retraining triggers) and writes one JSON log line per request and per prediction. "
            "Prometheus scrapes it every 10 s and evaluates alert rules; Grafana provides the "
            "dashboard.", y)
        y = heading(fig, "Components", y - 0.004)
        table(fig, [
            ["Inference API", "FastAPI + uvicorn, scikit-learn, mlflow-skinny", "flood/api.py, flood/inference.py"],
            ["Dashboard", "Streamlit + Altair", "ui/app.py"],
            ["Monitoring", "prometheus-client, PSI drift monitor, JSON logs", "flood/monitoring.py, monitoring/"],
            ["Serving assets", "DVC bundle stage (reference profile, 2022 archive)", "flood/bundle.py, serving/"],
            ["Containers", "python:3.11-slim image, docker compose (4 services)", "Dockerfile, docker-compose.yml"],
            ["CI/CD", "GitHub Actions, GHCR, Render deploy hooks", ".github/workflows/ci-cd.yml"],
            ["Retraining", "GitHub Actions + DVC + MLflow registry", ".github/workflows/retrain.yml"],
            ["Cloud", "Render free web services (Singapore), Blueprint", "render.yaml"],
            ["Tests", "pytest: data, features, models, pipeline, API, drift", "tests/"],
        ], ["Component", "Technology", "Code"], y, [0.17, 0.47, 0.36])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 3: CI/CD, containers and API
        fig = page("CI/CD, containers and the live API", 3)
        y = paragraph(fig,
            "The CI/CD workflow runs on every push and pull request: ruff lint and pytest run in "
            "parallel, then the image job builds the Docker image, starts it and checks /health, "
            "/predict and /metrics before pushing to GHCR; the deploy job triggers Render and "
            "waits for the live API to report healthy.", 0.925)
        image(fig, "ci_jobs.png", 0.07, y - 0.27, 0.86, 0.26,
              "GitHub Actions: passing lint, tests, image and deploy jobs")
        image(fig, "containers.png", 0.07, y - 0.37, 0.86, 0.075,
              "docker compose up --build: API, UI, Prometheus and Grafana running and healthy")
        image(fig, "api_predict.png", 0.07, 0.06, 0.43, y - 0.46,
              ("Live" if os.environ.get("LIVE_API_URL") else "Local Docker stack:")
              + " POST /predict for Kotri, 25 Aug 2022")
        image(fig, "ui.png", 0.52, 0.06, 0.41, y - 0.46, "Live Streamlit dashboard on Render" if os.environ.get("LIVE_UI_URL")
              else "Streamlit dashboard (local Docker stack)")
        pdf.savefig(fig)
        plt.close(fig)

        # Page 4: monitoring and retraining
        fig = page("Monitoring, drift and retraining", 4)
        y = paragraph(fig,
            "Grafana shows traffic by endpoint and status, p50/p95/p99 latency, client and "
            "server errors, warnings issued, the mean predicted probability and the population "
            "stability index of each monitored input against the 2010–2014 training data. "
            "Prometheus alerts fire when the API is down, has no model, exceeds 5% server errors, "
            "has p95 latency above 500 ms, or detects input drift.", 0.925)
        image(fig, "grafana.png", 0.07, y - 0.40, 0.86, 0.39,
              "Grafana dashboard after replaying 2022 monsoon traffic (scripts/traffic.py)")
        image(fig, "logs.png", 0.07, y - 0.50, 0.86, 0.085,
              "Structured JSON request and prediction logs from the API container")
        paragraph(fig,
            "Drift and retraining. The API keeps a window of the most recent issue days and, "
            "every 25 forecasts once 50 are available, computes PSI for discharge, rainfall, "
            "temperature, soil moisture, rolling sums and discharge change against quantile bins "
            "stored by the bundle stage. If at least half of these features exceed PSI 0.2, it "
            "sends a repository_dispatch (drift-detected) event, at most once per 24 h, to the "
            "Retrain workflow. That workflow pulls the DVC data, re-runs train, evaluate, register "
            "and bundle, pushes the outputs to DagsHub, commits the updated dvc.lock and redeploys "
            "Render so the API loads the new Staging version. It can also be run manually (with "
            "an option to re-ingest the sources) and runs monthly. Because the archive replays "
            "the 2022 monsoon, the traffic drifts from the training distribution, so this "
            "trigger is exercised end to end.", y - 0.53)
        pdf.savefig(fig)
        plt.close(fig)
    print(destination)


if __name__ == "__main__":
    main()
