"""Draw the Phase 2 architecture diagram to docs/architecture.png and .svg."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#111827"
MUTED = "#4b5563"
ZONES = {
    "sources": ("#f3f4f6", "#9ca3af"),
    "pipeline": ("#eff6ff", "#3b82f6"),
    "dagshub": ("#fef3c7", "#d97706"),
    "github": ("#f5f3ff", "#7c3aed"),
    "render": ("#ecfdf5", "#059669"),
    "monitoring": ("#fff1f2", "#e11d48"),
}


def zone(axis, x, y, w, h, kind, title):
    fill, edge = ZONES[kind]
    axis.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                       facecolor=fill, edgecolor=edge, linewidth=1.6)
    )
    axis.text(x + 0.18, y + h - 0.2, title, ha="left", va="top", fontsize=11.5,
              weight="bold", color=edge)


def box(axis, x, y, w, h, title, lines=(), kind="pipeline", size=9.5):
    edge = ZONES[kind][1]
    axis.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                       facecolor="white", edgecolor=edge, linewidth=1.2)
    )
    if lines:
        axis.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=size,
                  weight="bold", color=INK)
        axis.text(x + w / 2, y + h - 0.44, "\n".join(lines), ha="center", va="top",
                  fontsize=size - 1.2, color=MUTED, linespacing=1.4)
    else:
        axis.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size,
                  weight="bold", color=INK)
    return {"x": x, "y": y, "w": w, "h": h}


def side(b, where, offset=0.0):
    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
    return {
        "left": (x, y + h / 2 + offset),
        "right": (x + w, y + h / 2 + offset),
        "top": (x + w / 2 + offset, y + h),
        "bottom": (x + w / 2 + offset, y),
    }[where]


def arrow(axis, start, end, label=None, color=INK, rad=0.0, label_at=0.5, dx=0, dy=0.12,
          style="-|>", dashed=False):
    axis.add_patch(
        FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=13, color=color,
                        linewidth=1.3, connectionstyle=f"arc3,rad={rad}",
                        linestyle=(0, (4, 3)) if dashed else "-", shrinkA=2, shrinkB=2)
    )
    if label:
        x = start[0] + (end[0] - start[0]) * label_at + dx
        y = start[1] + (end[1] - start[1]) * label_at + dy
        axis.text(x, y, label, ha="center", va="center", fontsize=8, color=color,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.9})


def path_arrow(axis, points, color, label=None, label_point=None, dashed=False):
    style = (0, (4, 3)) if dashed else "-"
    xs, ys = zip(*points[:-1])
    axis.plot([*xs, points[-1][0]], [*ys, points[-1][1]], color=color, linewidth=1.3,
              linestyle=style, solid_capstyle="butt")
    arrow(axis, points[-2], points[-1], color=color, dashed=dashed)
    if label:
        axis.text(*label_point, label, ha="center", va="center", fontsize=8, color=color,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2, "alpha": 0.95})


def main():
    fig = plt.figure(figsize=(17, 10.5))
    axis = fig.add_axes([0, 0, 1, 1])
    axis.set_xlim(0, 17)
    axis.set_ylim(0, 10.5)
    axis.axis("off")
    axis.text(0.3, 10.2, "Sindh–Punjab Flood Warning — MLOps architecture", fontsize=17,
              weight="bold", color=INK, va="top")

    # Data sources
    zone(axis, 0.3, 5.5, 2.9, 4.1, "sources", "Data sources")
    box(axis, 0.5, 8.35, 2.5, 0.75, "GloFAS v4 discharge", ["Copernicus EWDS (GRIB)"], "sources")
    box(axis, 0.5, 7.45, 2.5, 0.75, "Flood thresholds", ["ECMWF 2-yr return period"], "sources")
    box(axis, 0.5, 6.55, 2.5, 0.75, "CHIRPS rainfall", ["ClimateSERV API"], "sources")
    box(axis, 0.5, 5.65, 2.5, 0.75, "ERA5 weather", ["Open-Meteo archive"], "sources")

    # DVC pipeline
    zone(axis, 3.7, 5.5, 5.6, 4.1, "pipeline", "Training pipeline · DVC (dvc.yaml)")
    names = ["thresholds", "ingest", "validate", "features", "train", "evaluate", "register",
             "bundle"]
    stages = {}
    for index, name in enumerate(names):
        row, column = divmod(index, 4)
        stages[name] = box(axis, 3.95 + column * 1.33, 8.3 - row * 1.25, 1.08, 0.62, name,
                           kind="pipeline", size=9)
    blue = "#3b82f6"
    for first, second in [*zip(names[:3], names[1:4]), *zip(names[4:7], names[5:8])]:
        arrow(axis, side(stages[first], "right"), side(stages[second], "left"), color=blue)
    features, train = side(stages["features"], "bottom"), side(stages["train"], "top")
    path_arrow(axis, [features, (features[0], 8.0), (train[0], 8.0), train], blue)
    axis.text(4.7, 6.45, "make run → dvc repro · lags, rolling sums, seasonality\n"
              "persistence / logistic regression / random forest\n"
              "bundle → serving/ reference profile + 2022 archive (git)",
              ha="left", va="top", fontsize=8, color=MUTED, linespacing=1.45)
    arrow(axis, (3.2, 8.1), side(stages["thresholds"], "left"), color="#6b7280")
    axis.text(3.45, 7.75, "download\n& cache", ha="center", va="center", fontsize=7.5,
              color="#6b7280")

    # DagsHub
    zone(axis, 9.8, 5.5, 3.4, 4.1, "dagshub", "DagsHub")
    dvc_store = box(axis, 10.0, 8.0, 3.0, 0.95, "DVC remote storage",
                    ["raw, validated & feature data", "trained models, reports"], "dagshub")
    tracking = box(axis, 10.0, 6.85, 3.0, 0.95, "MLflow tracking",
                   ["params, metrics, plots,", "data fingerprints, git commit"], "dagshub")
    registry = box(axis, 10.0, 5.7, 3.0, 0.95, "MLflow model registry",
                   ["sindh-punjab-flood-warning", "stage: Staging (+ threshold tag)"], "dagshub")
    orange = "#d97706"
    arrow(axis, (9.3, 8.75), side(dvc_store, "left", 0.25), "dvc push / pull", color=orange,
          dy=0.15)
    arrow(axis, (9.3, 7.45), side(tracking, "left"), "log runs", color=orange, dy=0.15)
    arrow(axis, (9.3, 6.3), side(registry, "left", 0.13), "register winner", color=orange,
          dy=0.15)

    # Legend
    axis.text(13.75, 9.5, "Legend", fontsize=10.5, weight="bold", color=INK, va="top")
    entries = [("#3b82f6", "-", "pipeline stages"), (orange, "-", "data & model storage"),
               ("#7c3aed", "-", "CI/CD"), ("#059669", "-", "serving traffic"),
               ("#e11d48", "-", "monitoring"), ("#e11d48", "--", "automated retraining loop")]
    for index, (color, style, text) in enumerate(entries):
        y = 9.05 - index * 0.36
        axis.plot([13.8, 14.4], [y, y], color=color, linestyle=style, linewidth=1.8)
        axis.text(14.55, y, text, fontsize=9, color=INK, va="center")

    # Users
    box(axis, 14.0, 5.6, 2.7, 1.1, "Users", ["browser · public REST (/docs)"], "render")

    # GitHub
    purple = "#7c3aed"
    zone(axis, 0.3, 0.3, 6.6, 4.7, "github", "GitHub")
    repo = box(axis, 0.55, 3.45, 2.3, 1.05, "Repository",
               ["code, tests, dvc.lock,", "serving bundle"], "github")
    box(axis, 3.2, 2.75, 3.45, 1.75, "Actions: CI/CD (every push)",
         ["1  ruff lint", "2  pytest (68 tests)", "3  docker build + smoke test",
          "4  push image → GHCR", "5  Render deploy hooks (main)"], "github")
    ghcr = box(axis, 0.55, 1.85, 2.3, 0.95, "GHCR", ["container images", ":sha and :latest"],
               "github")
    retrain = box(axis, 3.2, 0.55, 3.45, 1.75, "Actions: Retrain",
                  ["drift dispatch · monthly · manual", "dvc pull → repro train…bundle",
                   "dvc push, commit, redeploy"], "github")
    arrow(axis, side(repo, "right"), (3.2, 3.98), "push", color=purple)
    arrow(axis, (3.2, 3.0), side(ghcr, "right", 0.1), "image", color=purple, dy=0.15)

    # Render
    green = "#059669"
    zone(axis, 7.4, 0.3, 5.0, 4.7, "render", "Render (cloud, Docker)")
    ui = box(axis, 10.2, 3.45, 1.95, 1.15, "Streamlit UI",
             ["forecasts, hydrograph,", "CSV upload, drift view"], "render", size=9.5)
    api = box(axis, 7.65, 0.55, 4.5, 2.55, "FastAPI inference service",
              ["POST /predict · GET /health · GET /metrics", "GET /monitoring/drift · /reaches · /model",
               "online features = training features (tested)", "PSI drift monitor + retrain trigger",
               "structured JSON logs"], "render")
    arrow(axis, side(ui, "bottom"), (11.175, 3.1), color=green)
    axis.text(10.9, 3.27, "REST", fontsize=8, color=green, ha="center", va="center")
    arrow(axis, (14.0, 5.6), side(ui, "top", 0.45), "browser", color=green, label_at=0.45)
    arrow(axis, (6.65, 3.2), (7.65, 2.85), "deploy hook", color=purple, label_at=0.5, dy=-0.32)
    arrow(axis, (10.6, 5.7), (8.95, 3.1), "load Staging model", color=orange, label_at=0.14,
          dx=-0.35, dy=0.0)

    # Monitoring
    red = "#e11d48"
    zone(axis, 12.9, 0.3, 3.8, 4.7, "monitoring", "Monitoring (docker compose)")
    prometheus = box(axis, 13.15, 2.75, 3.3, 1.55, "Prometheus",
                     ["scrapes /metrics every 10 s", "alerts: down, no model,",
                      "errors, latency, drift"], "monitoring")
    grafana = box(axis, 13.15, 0.55, 3.3, 1.6, "Grafana",
                  ["requests, error rate, p50/p95/p99", "warnings, mean probability,",
                   "feature PSI, retrain triggers"], "monitoring")
    arrow(axis, side(api, "right", 0.6), side(prometheus, "left", -0.3), "scrape", color=red)
    arrow(axis, side(prometheus, "bottom"), side(grafana, "top"), "PromQL", color=red,
          dx=0.45, dy=0)

    # Retraining loop
    arrow(axis, side(api, "left", -0.55), side(retrain, "right", -0.15),
          "repository_dispatch\n(drift-detected)", color=red, dashed=True, label_at=0.5,
          dy=-0.38)
    start = side(retrain, "right", 0.45)
    target = side(stages["train"], "bottom")
    path_arrow(axis, [start, (7.15, start[1]), (7.15, 5.25), (target[0], 5.25),
                      (target[0], 5.5)], purple, dashed=True)
    arrow(axis, (target[0], 5.5), target, color=purple, dashed=True)
    axis.text(5.6, 5.25, "retrain → new registry version", fontsize=8, color=purple,
              ha="center", va="center", bbox={"facecolor": "white", "edgecolor": "none",
                                               "pad": 1.2})

    destination = Path("docs")
    destination.mkdir(exist_ok=True)
    fig.savefig(destination / "architecture.png", dpi=160)
    fig.savefig(destination / "architecture.svg")
    print(destination / "architecture.png")


if __name__ == "__main__":
    main()
