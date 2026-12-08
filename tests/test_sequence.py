import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from flood.sequence import (  # noqa: E402
    CHANNELS,
    build,
    channels,
    fit,
    fit_scaler,
    predict,
    scale,
    score,
    tune_threshold,
)

HORIZONS = [3, 4, 5, 6, 7]
OPTIONS = {
    "seed": 0,
    "batch_size": 32,
    "epochs": 25,
    "patience": 25,
    "learning_rate": 0.01,
    "weight_decay": 0.0,
}
SMALL = {
    "lstm": {"hidden_size": 16, "num_layers": 1, "dropout": 0.0},
    "transformer": {
        "d_model": 16,
        "nhead": 2,
        "num_layers": 1,
        "dim_feedforward": 32,
        "dropout": 0.0,
    },
}


def windows(count, length=30, seed=0):
    rng = np.random.default_rng(seed)
    X = np.stack(
        [
            rng.uniform(500, 2000, (count, length)),
            rng.uniform(0, 30, (count, length)),
            rng.uniform(280, 310, (count, length)),
            rng.uniform(0.1, 0.4, (count, length)),
        ],
        axis=-1,
    )
    keys = pd.DataFrame(
        {
            "reach_id": np.where(np.arange(count) % 2, "indus_kotri", "indus_sukkur"),
            "date": pd.Timestamp("2020-06-01") + pd.to_timedelta(np.arange(count), unit="D"),
        }
    )
    return X, keys


def test_channels_scale_discharge_by_threshold_and_add_the_season():
    X, keys = windows(4)
    result = channels(X, keys, pd.Series({"indus_kotri": 1000.0, "indus_sukkur": 2000.0}))
    assert result.shape == (4, 30, len(CHANNELS))
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[0, :, 0], X[0, :, 0] / 2000.0, rtol=1e-6)
    np.testing.assert_allclose(result[1, :, 0], X[1, :, 0] / 1000.0, rtol=1e-6)
    np.testing.assert_allclose(result[..., 1], np.log1p(X[..., 1]), rtol=1e-6)
    last_day = keys.date.iloc[0].dayofyear
    assert result[0, -1, 4] == pytest.approx(np.sin(2 * np.pi * last_day / 365.25), abs=1e-6)
    with pytest.raises(ValueError, match="threshold"):
        channels(X, keys, pd.Series({"indus_kotri": 1000.0}))


def test_scaler_uses_training_statistics_only():
    train = np.random.default_rng(1).normal(5, 2, (50, 30, 3)).astype(np.float32)
    scaler = fit_scaler(train)
    scaled = scale(train, scaler)
    np.testing.assert_allclose(scaled.reshape(-1, 3).mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(scaled.reshape(-1, 3).std(0), 1, atol=1e-3)
    assert scale(train + 10, scaler).mean() > 4


@pytest.mark.parametrize("name", ["lstm", "transformer"])
def test_models_return_one_probability_per_horizon(name):
    model = build(name, SMALL[name], len(CHANNELS), len(HORIZONS), 30)
    X = np.random.default_rng(2).normal(size=(7, 30, len(CHANNELS))).astype(np.float32)
    probability = predict(model, X, batch_size=3)
    assert probability.shape == (7, len(HORIZONS))
    assert ((probability >= 0) & (probability <= 1)).all()


@pytest.mark.parametrize("name", ["lstm", "transformer"])
def test_models_learn_a_rising_river(name):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 30, len(CHANNELS))).astype(np.float32)
    rising = rng.random(400) < 0.25
    X[rising, -5:, 0] += 3.0
    y = np.repeat(rising[:, None], len(HORIZONS), axis=1).astype(np.float32)
    split = 300
    model = build(name, SMALL[name], len(CHANNELS), len(HORIZONS), 30)
    history = fit(model, (X[:split], y[:split]), (X[split:], y[split:]), OPTIONS, seed=0)
    assert history[0]["train_loss"] > history[-1]["train_loss"]
    assert max(row["validation_pr_auc"] for row in history) > 0.9
    probability = predict(model, X[split:])
    threshold = tune_threshold(y[split:].ravel(), probability.ravel())
    keys = pd.DataFrame({"reach_id": ["indus_kotri"] * (400 - split)})
    result = score(y[split:], probability, keys, threshold, HORIZONS)
    assert set(result["per_horizon"]) == {str(h) for h in HORIZONS}
    assert result["test"]["f1"] > 0.8
    assert result["per_reach"]["indus_kotri"]["samples"] == (400 - split) * len(HORIZONS)
