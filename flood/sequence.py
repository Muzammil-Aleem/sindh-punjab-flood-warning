import copy
import subprocess
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, f1_score
from torch import nn

from flood.common import config, digest, write_json
from flood.train import metrics, setup_tracking

CHANNELS = [
    "discharge_ratio",
    "log_rainfall",
    "temperature",
    "soil_moisture",
    "day_sin",
    "day_cos",
]


def channels(X, keys, thresholds):
    X = np.asarray(X, dtype=np.float64)
    length = X.shape[1]
    limit = keys.reach_id.map(thresholds).to_numpy(dtype=np.float64)
    if np.isnan(limit).any():
        raise ValueError("Every sequence needs a reach threshold")
    ends = pd.to_datetime(keys.date).to_numpy().astype("datetime64[D]")
    days = ends[:, None] - np.arange(length - 1, -1, -1).astype("timedelta64[D]")
    day_of_year = pd.DatetimeIndex(days.ravel()).dayofyear.to_numpy().reshape(days.shape)
    angle = 2 * np.pi * day_of_year / 365.25
    result = np.stack(
        [
            X[..., 0] / limit[:, None],
            np.log1p(X[..., 1]),
            X[..., 2],
            X[..., 3],
            np.sin(angle),
            np.cos(angle),
        ],
        axis=-1,
    )
    return result.astype(np.float32)


def fit_scaler(X):
    flat = X.reshape(-1, X.shape[-1]).astype(np.float64)
    std = flat.std(axis=0)
    std[std == 0] = 1.0
    return {"mean": flat.mean(axis=0).tolist(), "std": std.tolist()}


def scale(X, scaler):
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    return ((X - mean) / std).astype(np.float32)


class LSTMClassifier(nn.Module):

    def __init__(self, n_features, horizons, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, horizons))

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.head(output[:, -1])


class TransformerClassifier(nn.Module):

    def __init__(
        self,
        n_features,
        horizons,
        length,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.1,
    ):
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)
        self.position = nn.Parameter(torch.zeros(1, length, d_model))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, horizons))

    def forward(self, x):
        hidden = self.encoder(self.embed(x) + self.position[:, : x.shape[1]])
        return self.head(hidden.mean(dim=1))


def build(name, params, n_features, horizons, length):
    if name == "lstm":
        return LSTMClassifier(n_features, horizons, **params)
    if name == "transformer":
        return TransformerClassifier(n_features, horizons, length, **params)
    raise ValueError(f"Unknown sequence model: {name}")


def predict(model, X, batch_size=1024):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(X[start : start + batch_size]))
            parts.append(torch.sigmoid(model(batch)).numpy())
    return np.concatenate(parts).astype(np.float64)


def fit(model, train, validation, options, seed):
    torch.manual_seed(seed)
    X, y = torch.from_numpy(train[0]), torch.from_numpy(train[1])
    positives = y.sum(dim=0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(y) - positives) / positives.clamp(min=1))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"]
    )
    generator = torch.Generator().manual_seed(seed)
    best, best_state, stale, history = -1.0, None, 0, []
    for epoch in range(options["epochs"]):
        model.train()
        order = torch.randperm(len(X), generator=generator)
        total = 0.0
        for start in range(0, len(order), options["batch_size"]):
            index = order[start : start + options["batch_size"]]
            optimizer.zero_grad()
            loss = loss_fn(model(X[index]), y[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(index)
        score = float(
            average_precision_score(validation[1].ravel(), predict(model, validation[0]).ravel())
        )
        history.append(
            {"epoch": epoch, "train_loss": total / len(order), "validation_pr_auc": score}
        )
        if score > best:
            best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= options["patience"]:
                break
    model.load_state_dict(best_state)
    return history


def tune_threshold(y, probability):
    grid = np.linspace(0.05, 0.95, 19)
    return float(
        max(
            grid,
            key=lambda value: (
                f1_score(y, probability >= value, zero_division=0),
                -abs(value - 0.5),
            ),
        )
    )


def score(y, probability, keys, threshold, horizons):
    result = {"test": metrics(y.ravel(), probability.ravel(), threshold), "per_horizon": {}}
    for column, horizon in enumerate(horizons):
        values = metrics(y[:, column], probability[:, column], threshold)
        values.update(samples=len(y), positive_samples=int(y[:, column].sum()))
        result["per_horizon"][str(horizon)] = values
    result["per_reach"] = {}
    for reach, index in keys.groupby("reach_id").indices.items():
        values = metrics(y[index].ravel(), probability[index].ravel(), threshold)
        values.update(samples=int(y[index].size), positive_samples=int(y[index].sum()))
        result["per_reach"][reach] = values
    return result


def flat_metrics(result):
    values = {f"test_{key}": value for key, value in result["test"].items()}
    for horizon, items in result["per_horizon"].items():
        values.update({f"test_h{horizon}_{key}": value for key, value in items.items()})
    for reach, items in result["per_reach"].items():
        values.update({f"test_{reach}_{key}": value for key, value in items.items()})
    return {key: value for key, value in values.items() if value is not None}


def load_split(name, thresholds):
    arrays = np.load(f"data/features/sequences_{name}.npz")
    keys = pd.read_parquet(f"data/features/sequence_keys_{name}.parquet")
    return channels(arrays["X"], keys, thresholds), arrays["y"].astype(np.float32), keys


def train_sequence():
    cfg = config()
    options = cfg["sequence_models"]
    horizons = cfg["features"]["horizons"]
    length = cfg["features"]["sequence_length"]
    seed = options["seed"]
    thresholds = pd.read_csv("data/validated/thresholds.csv").set_index("reach_id").threshold
    inputs = options["inputs"]
    unknown = set(inputs) - set(CHANNELS)
    if unknown:
        raise ValueError(f"Unknown sequence inputs: {sorted(unknown)}")
    columns = [CHANNELS.index(name) for name in inputs]
    data = {}
    for name in ["train", "validation", "test"]:
        X, y, keys = load_split(name, thresholds)
        data[name] = (X[..., columns], y, keys)
    scaler = fit_scaler(data["train"][0])
    data = {name: (scale(X, scaler), y, keys) for name, (X, y, keys) in data.items()}
    setup_tracking(cfg)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
    )
    destination = Path("models_sequence")
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "input": {
            "channels": inputs,
            "sequence_length": length,
            "horizons": horizons,
            "rows": {name: len(value[1]) for name, value in data.items()},
        },
        "selection_split": "validation",
        "registered": False,
        "models": {},
    }
    for name in ["lstm", "transformer"]:
        params = options[name]
        torch.manual_seed(seed)
        model = build(name, params, len(inputs), len(horizons), length)
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(
                {
                    "model_family": name,
                    "input": "30-day sequences",
                    "dataset_sha256": digest("data/features/sequences_train.npz"),
                    "git_commit": commit or "uncommitted",
                    "git_dirty": str(dirty).lower(),
                    "label_source": "GloFAS_reanalysis_return_period_exceedance",
                    "selection_split": "validation",
                    "registered": "false",
                }
            )
            shared = {
                key: options[key]
                for key in options
                if key not in {"lstm", "transformer", "inputs"}
            }
            mlflow.log_params(
                {
                    **params,
                    **shared,
                    "inputs": ",".join(inputs),
                    "sequence_length": length,
                    "train_rows": len(data["train"][1]),
                    "validation_rows": len(data["validation"][1]),
                    "parameters": sum(p.numel() for p in model.parameters()),
                }
            )
            history = fit(model, data["train"][:2], data["validation"][:2], options, seed)
            for row in history:
                mlflow.log_metrics(
                    {
                        "epoch_train_loss": row["train_loss"],
                        "epoch_validation_pr_auc": row["validation_pr_auc"],
                    },
                    step=row["epoch"],
                )
            validation_probability = predict(model, data["validation"][0])
            threshold = tune_threshold(
                data["validation"][1].ravel(), validation_probability.ravel()
            )
            validation = metrics(
                data["validation"][1].ravel(), validation_probability.ravel(), threshold
            )
            test_probability = predict(model, data["test"][0])
            result = score(
                data["test"][1], test_probability, data["test"][2], threshold, horizons
            )
            mlflow.log_param("decision_threshold", threshold)
            best = max(history, key=lambda row: row["validation_pr_auc"])
            mlflow.log_param("best_epoch", best["epoch"])
            mlflow.log_metrics(
                {f"validation_{k}": v for k, v in validation.items() if v is not None}
            )
            mlflow.log_metrics(flat_metrics(result))
            checkpoint = destination / f"{name}.pt"
            torch.save(
                {
                    "name": name,
                    "params": params,
                    "state_dict": model.state_dict(),
                    "scaler": scaler,
                    "threshold": threshold,
                    "channels": inputs,
                    "horizons": horizons,
                    "sequence_length": length,
                },
                checkpoint,
            )
            mlflow.log_artifact(str(checkpoint), "checkpoint")
            sample = data["train"][0][:5]
            mlflow.pytorch.log_model(
                model,
                artifact_path="model",
                signature=infer_signature(sample, predict(model, sample)),
                pip_requirements=["torch==2.2.2", "numpy==1.26.4", "mlflow==2.22.2"],
                code_paths=["flood"],
            )
            mlflow.log_artifact("params.yaml")
            mlflow.log_artifact("requirements-sequence.txt")
            report["models"][name] = {
                "run_id": run.info.run_id,
                "threshold": threshold,
                "epochs_run": len(history),
                "parameters": sum(p.numel() for p in model.parameters()),
                "validation": validation,
                **result,
            }
            print(f"{name}: test {result['test']}", flush=True)
    write_json("reports/sequence_evaluation.json", report)


if __name__ == "__main__":
    train_sequence()
