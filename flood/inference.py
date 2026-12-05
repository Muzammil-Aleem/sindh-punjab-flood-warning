"""Online feature construction and prediction for the serving API.

The features built here must match ``flood.features.engineer`` exactly for the
final day of a history window; ``tests/test_inference.py`` checks that parity.
"""

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flood.validate import VARIABLES

log = logging.getLogger("flood.inference")


def required_history(options):
    """Days of consecutive observations needed to build every feature."""
    return max(max(options["lags"]) + 1, max(options["rolling_windows"]), 2)


def history_features(history, threshold, options, feature_names):
    """Return one feature row per horizon, issued on the last day of ``history``."""
    needed = required_history(options)
    group = history.sort_values("date").reset_index(drop=True)
    if len(group) < needed:
        raise ValueError(f"At least {needed} consecutive daily observations are required")
    group = group.iloc[-needed:].reset_index(drop=True)
    if not group.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError("Observations must be consecutive daily values")
    values = {variable: group[variable].to_numpy(dtype=np.float64) for variable in VARIABLES}
    last = needed - 1
    row = {variable: values[variable][last] for variable in VARIABLES}
    for variable in VARIABLES:
        for lag in options["lags"]:
            row[f"{variable}_lag_{lag}"] = values[variable][last - lag]
    for variable in ["rainfall", "discharge"]:
        for window in options["rolling_windows"]:
            row[f"{variable}_sum_{window}"] = values[variable][-window:].sum()
    row["discharge_change"] = values["discharge"][last] - values["discharge"][last - 1]
    day = group.date.iloc[last].dayofyear
    row["day_sin"] = np.sin(2 * np.pi * day / 365.25)
    row["day_cos"] = np.cos(2 * np.pi * day / 365.25)
    row["threshold"] = float(threshold)
    frame = pd.DataFrame([{**row, "horizon": horizon} for horizon in options["horizons"]])
    return frame[feature_names]


class Predictor:
    """A loaded classifier together with the serving bundle it was trained against."""

    def __init__(self, model, bundle, metadata):
        self.model = model
        self.bundle = bundle
        self.metadata = metadata
        self.options = bundle["reference"]["options"]
        self.features = bundle["reference"]["features"]
        self.thresholds = bundle["reference"]["thresholds"]
        self.history = bundle["history"]

    @property
    def decision_threshold(self):
        return float(getattr(self.model, "threshold", 0.5))

    def archived(self, reach_id, issue_date):
        """History ending on ``issue_date`` from the bundled archive."""
        rows = self.history[self.history.reach_id == reach_id]
        issue_date = pd.Timestamp(issue_date)
        if rows.empty or issue_date not in set(rows.date):
            first, last = self.archive_range(reach_id)
            raise LookupError(f"No archived observations for {reach_id} on {issue_date.date()}; "
                              f"available issue dates are {first} to {last}")
        return rows[rows.date <= issue_date]

    def archive_range(self, reach_id):
        rows = self.history[self.history.reach_id == reach_id]
        if rows.empty:
            return None, None
        first = rows.date.min() + pd.Timedelta(days=required_history(self.options) - 1)
        return str(first.date()), str(rows.date.max().date())

    def predict(self, reach_id, history):
        if reach_id not in self.thresholds:
            raise KeyError(reach_id)
        threshold = self.thresholds[reach_id]
        features = history_features(history, threshold, self.options, self.features)
        probability = self.model.predict_proba(features)[:, 1]
        warning = self.model.predict(features).astype(bool)
        issue = pd.Timestamp(history.date.max())
        observed = self.history[self.history.reach_id == reach_id].set_index("date").discharge
        forecasts = []
        for horizon, value, flag in zip(self.options["horizons"], probability, warning):
            target = issue + pd.Timedelta(days=int(horizon))
            outcome = None
            if target in observed.index:
                outcome = bool(observed.loc[target] >= threshold)
            forecasts.append(
                {
                    "horizon_days": int(horizon),
                    "target_date": str(target.date()),
                    "probability": round(float(value), 6),
                    "warning": bool(flag),
                    "observed_exceedance": outcome,
                }
            )
        return {
            "reach_id": reach_id,
            "issue_date": str(issue.date()),
            "flood_threshold_m3s": round(float(threshold), 3),
            "current_discharge_m3s": round(float(history.sort_values("date").discharge.iloc[-1]), 3),
            "decision_threshold": self.decision_threshold,
            "warning": any(item["warning"] for item in forecasts),
            "max_probability": max(item["probability"] for item in forecasts),
            "forecasts": forecasts,
        }, features


def load_bundle(directory):
    directory = Path(directory)
    reference = json.loads((directory / "reference.json").read_text())
    history = pd.read_parquet(directory / "history.parquet")
    history["date"] = pd.to_datetime(history.date)
    return {"reference": reference, "history": history}


def registry_version(uri):
    """Resolve ``models:/<name>/<stage-or-version>`` to its registry metadata."""
    from mlflow.tracking import MlflowClient

    name, selector = uri.removeprefix("models:/").split("/", 1)
    client = MlflowClient()
    if selector.isdigit():
        version = client.get_model_version(name, selector)
    else:
        version = client.get_latest_versions(name, stages=[selector])[0]
    return {"name": name, "version": str(version.version), "stage": version.current_stage,
            "run_id": version.run_id}


def load_model():
    """Load the model from the MLflow registry, falling back to a local file.

    ``MODEL_SOURCE`` selects ``registry``, ``local`` or ``auto`` (registry when
    ``MLFLOW_TRACKING_URI`` is set, then the local file).
    """
    source = os.environ.get("MODEL_SOURCE", "auto")
    uri = os.environ.get("MODEL_URI", "models:/sindh-punjab-flood-warning/Staging")
    path = Path(os.environ.get("MODEL_PATH", "models/random_forest.joblib"))
    errors = []
    if source in {"auto", "registry"} and os.environ.get("MLFLOW_TRACKING_URI"):
        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
            model = mlflow.sklearn.load_model(uri)
            metadata = {"source": "mlflow_registry", "uri": uri}
            try:
                metadata.update(registry_version(uri))
            except Exception as error:  # metadata is informative only
                log.warning("Could not resolve registry metadata: %s", error)
            return model, metadata
        except Exception as error:
            errors.append(f"registry: {error}")
            log.warning("Registry model load failed: %s", error)
    elif source == "registry":
        errors.append("registry: MLFLOW_TRACKING_URI is not set")
    if source in {"auto", "local"}:
        if path.is_file():
            return joblib.load(path), {"source": "local_file", "uri": str(path)}
        errors.append(f"local: {path} does not exist")
    raise RuntimeError("No model could be loaded (" + "; ".join(errors) + ")")


def load_predictor(bundle_directory=None):
    bundle = load_bundle(bundle_directory or os.environ.get("BUNDLE_DIR", "serving"))
    model, metadata = load_model()
    return Predictor(model, bundle, metadata)
