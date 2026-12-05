"""DVC stage: export the small, versioned assets the serving container needs.

* ``serving/reference.json``: feature schema, thresholds and the training-data
  reference profile used for drift detection.
* ``serving/history.parquet``: the held-out observation archive the API and UI
  use for demonstration forecasts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from flood.common import config, digest, write_json
from flood.inference import required_history
from flood.validate import VARIABLES

MONITORED = [
    *VARIABLES,
    "rainfall_sum_7",
    "rainfall_sum_30",
    "discharge_sum_7",
    "discharge_sum_30",
    "discharge_change",
]


def drift_profile(frame, features=MONITORED, bins=10):
    """Quantile bins and proportions of the reference data for PSI."""
    profile = {}
    for feature in features:
        values = frame[feature].to_numpy(dtype=np.float64)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1))[1:-1])
        counts = np.histogram(values, np.concatenate([[-np.inf], edges, [np.inf]]))[0]
        profile[feature] = {
            "edges": edges.tolist(),
            "proportions": (counts / counts.sum()).tolist(),
            "mean": float(values.mean()),
            "std": float(values.std()),
        }
    return profile


def reference(train, thresholds, schema, cfg):
    issue_days = train.drop_duplicates(["reach_id", "date"])
    return {
        "features": schema["features"],
        "options": {
            key: cfg["features"][key] for key in ["lags", "rolling_windows", "horizons"]
        },
        "thresholds": {
            row.reach_id: float(row.threshold) for row in thresholds.itertuples()
        },
        "reaches": cfg["data"]["reaches"],
        "drift": {
            "reference": "train",
            "rows": len(issue_days),
            "first_issue": str(issue_days.date.min().date()),
            "last_issue": str(issue_days.date.max().date()),
            "profile": drift_profile(issue_days),
        },
    }


def archive(series, cfg):
    first_issue = pd.Timestamp(cfg["split"]["validation_end"]) + pd.Timedelta(days=1)
    start = first_issue - pd.Timedelta(days=required_history(cfg["features"]) - 1)
    rows = series[series.date >= start].sort_values(["reach_id", "date"])
    return rows[["date", "reach_id", *VARIABLES]].reset_index(drop=True)


def build_bundle():
    cfg = config()
    schema = json.loads(Path("data/features/schema.json").read_text())
    train = pd.read_parquet("data/features/train.parquet")
    thresholds = pd.read_csv("data/validated/thresholds.csv")
    series = pd.read_parquet("data/validated/series.parquet")
    target = Path("serving")
    target.mkdir(exist_ok=True)
    value = reference(train, thresholds, schema, cfg)
    value["drift"]["dataset_sha256"] = digest("data/features/train.parquet")
    write_json(target / "reference.json", value)
    archive(series, cfg).to_parquet(target / "history.parquet", index=False)


if __name__ == "__main__":
    build_bundle()
