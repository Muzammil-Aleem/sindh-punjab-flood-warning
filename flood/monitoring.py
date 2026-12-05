"""Service metrics, input drift detection and the retraining trigger."""

import json
import logging
import threading
import time
from collections import deque

import numpy as np
import requests
from prometheus_client import Counter, Gauge, Histogram, Info

log = logging.getLogger("flood.monitoring")

REQUESTS = Counter(
    "flood_api_requests_total", "HTTP requests handled", ["method", "endpoint", "status"]
)
LATENCY = Histogram(
    "flood_api_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
EXCEPTIONS = Counter("flood_api_exceptions_total", "Unhandled exceptions", ["endpoint"])
PREDICTIONS = Counter(
    "flood_predictions_total", "Forecasts issued", ["reach_id", "horizon", "warning"]
)
PROBABILITY = Histogram(
    "flood_prediction_probability",
    "Predicted exceedance probability",
    buckets=tuple(np.round(np.linspace(0.05, 1.0, 20), 2)),
)
MODEL_LOADED = Gauge("flood_model_loaded", "1 when a model is loaded")
MODEL_INFO = Info("flood_model", "Serving model metadata")
DRIFT_PSI = Gauge("flood_feature_drift_psi", "Population stability index", ["feature"])
DRIFT_SHARE = Gauge("flood_drift_share", "Share of monitored features with PSI above threshold")
DATASET_DRIFT = Gauge("flood_dataset_drift", "1 when dataset-level drift is detected")
DRIFT_WINDOW = Gauge("flood_drift_window_size", "Recent issue days held for drift checks")
RETRAIN_TRIGGERS = Counter(
    "flood_retrain_triggers_total", "Retraining requests sent", ["outcome"]
)


def psi(proportions, edges, values, epsilon=1e-4):
    """Population stability index of ``values`` against reference quantile bins."""
    counts = np.histogram(values, np.concatenate([[-np.inf], edges, [np.inf]]))[0]
    current = np.clip(counts / max(counts.sum(), 1), epsilon, None)
    expected = np.clip(np.asarray(proportions, dtype=float), epsilon, None)
    return float(np.sum((current - expected) * np.log(current / expected)))


class RetrainTrigger:
    """Starts the GitHub Actions retraining workflow via ``repository_dispatch``."""

    def __init__(self, repository=None, token=None, cooldown_seconds=86400, post=requests.post):
        self.repository = repository
        self.token = token
        self.cooldown = cooldown_seconds
        self.post = post
        self.last = None
        self.lock = threading.Lock()

    @property
    def configured(self):
        return bool(self.repository and self.token)

    def __call__(self, report):
        if not self.configured:
            RETRAIN_TRIGGERS.labels("not_configured").inc()
            log.info(json.dumps({"event": "retrain_skipped", "reason": "not_configured"}))
            return "not_configured"
        with self.lock:
            now = time.time()
            if self.last is not None and now - self.last < self.cooldown:
                RETRAIN_TRIGGERS.labels("cooldown").inc()
                return "cooldown"
            self.last = now
        payload = {
            "event_type": "drift-detected",
            "client_payload": {
                "drift_share": report["drift_share"],
                "drifted_features": [
                    name for name, item in report["features"].items() if item["drift"]
                ],
                "window": report["window"],
            },
        }
        try:
            response = self.post(
                f"https://api.github.com/repos/{self.repository}/dispatches",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Accept": "application/vnd.github+json",
                },
                timeout=15,
            )
            outcome = "sent" if response.status_code == 204 else f"http_{response.status_code}"
        except requests.RequestException as error:
            outcome = "error"
            log.warning("Retraining trigger failed: %s", error)
        RETRAIN_TRIGGERS.labels(outcome).inc()
        log.info(json.dumps({"event": "retrain_trigger", "outcome": outcome, **payload}))
        return outcome


class DriftMonitor:
    """Keeps a window of recent inputs and compares it with the training profile."""

    def __init__(
        self,
        profile,
        window=500,
        min_samples=50,
        check_every=25,
        psi_threshold=0.2,
        share_threshold=0.5,
        trigger=None,
    ):
        self.profile = profile
        self.rows = deque(maxlen=window)
        self.min_samples = min_samples
        self.check_every = check_every
        self.psi_threshold = psi_threshold
        self.share_threshold = share_threshold
        self.trigger = trigger
        self.seen = 0
        self.last_report = None
        self.lock = threading.Lock()

    def observe(self, features):
        """Record one issue day (a mapping of feature name to value)."""
        with self.lock:
            self.rows.append({name: float(features[name]) for name in self.profile})
            self.seen += 1
            DRIFT_WINDOW.set(len(self.rows))
            due = self.seen % self.check_every == 0 and len(self.rows) >= self.min_samples
        if due:
            report = self.report()
            if report["dataset_drift"] and self.trigger is not None:
                threading.Thread(target=self.trigger, args=(report,), daemon=True).start()

    def report(self):
        with self.lock:
            rows = list(self.rows)
        result = {
            "reference": "train",
            "window": len(rows),
            "min_samples": self.min_samples,
            "psi_threshold": self.psi_threshold,
            "share_threshold": self.share_threshold,
            "status": "insufficient_data",
            "dataset_drift": False,
            "drift_share": None,
            "features": {},
        }
        if len(rows) < self.min_samples:
            return result
        drifted = 0
        for name, reference in self.profile.items():
            values = np.array([row[name] for row in rows])
            score = psi(reference["proportions"], np.asarray(reference["edges"]), values)
            drift = score > self.psi_threshold
            drifted += drift
            DRIFT_PSI.labels(name).set(score)
            result["features"][name] = {
                "psi": round(score, 4),
                "drift": bool(drift),
                "reference_mean": round(reference["mean"], 4),
                "current_mean": round(float(values.mean()), 4),
            }
        share = drifted / len(self.profile)
        result.update(
            status="checked",
            drift_share=round(share, 4),
            dataset_drift=bool(share >= self.share_threshold),
        )
        DRIFT_SHARE.set(share)
        DATASET_DRIFT.set(int(result["dataset_drift"]))
        self.last_report = result
        return result
