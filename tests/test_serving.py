import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from flood.api import create_app
from flood.bundle import MONITORED, archive, reference
from flood.estimators import ThresholdClassifier
from flood.features import engineer, split_rows
from flood.inference import Predictor, history_features, required_history
from flood.monitoring import DriftMonitor, RetrainTrigger, psi


@pytest.fixture
def engineered(observations, thresholds, cfg):
    table, names, _, _ = engineer(observations, thresholds, cfg)
    return table, names


@pytest.fixture
def predictor(engineered, observations, thresholds, cfg):
    table, names = engineered
    train = split_rows(table, cfg)["train"]
    schema = {"features": names}
    estimator = RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0)
    model = ThresholdClassifier(estimator.fit(train[names], train.label), 0.4)
    bundle = {
        "reference": reference(train, thresholds, schema, cfg),
        "history": archive(observations, cfg),
    }
    return Predictor(model, bundle, {"source": "test", "version": "7"})


@pytest.fixture
def client(predictor):
    with TestClient(create_app(loader=lambda: predictor)) as value:
        yield value


def test_online_features_match_training_features(engineered, observations, thresholds, cfg):
    table, names = engineered
    threshold = float(thresholds.threshold.iloc[0])
    for (reach, issue), rows in list(table.groupby(["reach_id", "date"]))[::97]:
        history = observations[(observations.reach_id == reach) & (observations.date <= issue)]
        online = history_features(history, threshold, cfg["features"], names)
        offline = rows.sort_values("horizon")[names].reset_index(drop=True)
        np.testing.assert_allclose(online.to_numpy(float), offline.to_numpy(float), rtol=1e-12)


def test_online_features_reject_short_or_gappy_history(observations, cfg, engineered):
    _, names = engineered
    history = observations[observations.reach_id == "indus_kotri"]
    needed = required_history(cfg["features"])
    with pytest.raises(ValueError, match="At least"):
        history_features(history.head(needed - 1), 1.0, cfg["features"], names)
    gappy = history.head(needed + 5).drop(history.index[needed])
    with pytest.raises(ValueError, match="consecutive"):
        history_features(gappy, 1.0, cfg["features"], names)


def test_archive_starts_one_history_window_before_the_test_year(observations, cfg):
    rows = archive(observations, cfg)
    first_issue = pd.Timestamp(cfg["split"]["validation_end"]) + pd.Timedelta(days=1)
    expected = first_issue - pd.Timedelta(days=required_history(cfg["features"]) - 1)
    assert rows.date.min() == expected
    assert set(rows.columns) == {"date", "reach_id", "discharge", "rainfall", "temperature",
                                 "soil_moisture"}


def test_health_and_model_metadata(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model"]["version"] == "7"
    model = client.get("/model").json()
    assert model["decision_threshold"] == 0.4
    assert model["horizons_days"] == [3, 4, 5, 6, 7]


def test_predict_from_archive_and_from_observations_agree(client, predictor):
    archived = client.post("/predict", json={"reach_id": "indus_kotri", "date": "2022-06-15"})
    assert archived.status_code == 200
    body = archived.json()
    assert [item["horizon_days"] for item in body["forecasts"]] == [3, 4, 5, 6, 7]
    assert all(item["observed_exceedance"] is not None for item in body["forecasts"])
    assert body["model"]["version"] == "7"
    history = predictor.archived("indus_kotri", "2022-06-15").tail(40)
    observations = history.assign(date=history.date.dt.strftime("%Y-%m-%d"))
    supplied = client.post(
        "/predict",
        json={
            "reach_id": "indus_kotri",
            "observations": observations.drop(columns="reach_id").to_dict(orient="records"),
        },
    ).json()
    assert supplied["input_source"] == "request"
    assert [item["probability"] for item in supplied["forecasts"]] == [
        item["probability"] for item in body["forecasts"]
    ]


@pytest.mark.parametrize(
    "payload, status",
    [
        ({"reach_id": "indus_nowhere", "date": "2022-06-15"}, 422),
        ({"reach_id": "indus_kotri", "date": "2015-06-15"}, 404),
        ({"reach_id": "indus_kotri", "date": "2022-06-15", "observations": []}, 422),
        (
            {
                "reach_id": "indus_kotri",
                "observations": [
                    {"date": "2022-01-01", "discharge": 1.0, "rainfall": 0.0,
                     "temperature": 290.0, "soil_moisture": 0.2}
                ],
            },
            422,
        ),
        (
            {
                "reach_id": "indus_kotri",
                "observations": [
                    {"date": "2022-01-01", "discharge": -5.0, "rainfall": 0.0,
                     "temperature": 290.0, "soil_moisture": 0.2}
                ],
            },
            422,
        ),
    ],
)
def test_predict_rejects_invalid_requests(client, payload, status):
    assert client.post("/predict", json=payload).status_code == status


def test_metrics_and_drift_endpoints(client):
    client.post("/predict", json={"reach_id": "indus_guddu", "date": "2022-03-01"})
    metrics = client.get("/metrics").text
    assert 'flood_api_requests_total{endpoint="/predict",method="POST",status="200"}' in metrics
    assert "flood_api_request_duration_seconds_bucket" in metrics
    assert "flood_predictions_total" in metrics
    drift = client.get("/monitoring/drift").json()
    assert drift["status"] == "insufficient_data"
    assert drift["window"] >= 1


def test_health_reports_unavailable_model():
    def failing():
        raise RuntimeError("registry unreachable")

    with TestClient(create_app(loader=failing)) as client:
        response = client.get("/health")
        assert response.status_code == 503
        assert "registry unreachable" in response.json()["error"]
        assert client.post("/predict", json={"reach_id": "indus_kotri"}).status_code == 503


def test_psi_is_small_for_reference_data_and_large_after_a_shift():
    rng = np.random.default_rng(0)
    values = rng.normal(size=5000)
    edges = np.quantile(values, np.linspace(0, 1, 11)[1:-1])
    proportions = np.full(10, 0.1)
    assert psi(proportions, edges, rng.normal(size=2000)) < 0.05
    assert psi(proportions, edges, rng.normal(loc=1.5, size=2000)) > 0.5


def test_drift_monitor_triggers_retraining_once_per_cooldown(predictor):
    calls = []

    class Response:
        status_code = 204

    def post(url, json, headers, timeout):
        calls.append((url, json))
        return Response()

    trigger = RetrainTrigger("owner/repo", "token", cooldown_seconds=3600, post=post)
    profile = predictor.bundle["reference"]["drift"]["profile"]
    monitor = DriftMonitor(profile, min_samples=10, check_every=5, trigger=None)
    shifted = {name: profile[name]["mean"] + 50 * (profile[name]["std"] + 1) for name in MONITORED}
    for _ in range(10):
        monitor.observe(shifted)
    report = monitor.report()
    assert report["dataset_drift"] and report["drift_share"] == 1.0
    assert trigger(report) == "sent"
    assert trigger(report) == "cooldown"
    assert len(calls) == 1
    url, payload = calls[0]
    assert url == "https://api.github.com/repos/owner/repo/dispatches"
    assert payload["event_type"] == "drift-detected"
    assert RetrainTrigger()(report) == "not_configured"
