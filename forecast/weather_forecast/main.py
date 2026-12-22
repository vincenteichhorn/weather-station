import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from collators import WeatherCollator
from criterions import laplace_nll
from datasets import WeatherDataset
from metrics import (
    TARGET_VARIABLES,
    estimate_min_std,
    forecast_metrics,
    persistence_metrics,
    relative_mae_score,
)
from model import WeatherProbabilisticMLP

DATA_DIR = "data/weather-data"
MODEL_FOLDER = "weather-probabilistic-mlp"
LOOKBACK_HOURS = 24
HORIZON_HOURS = 24
TIME_FEATURES = ("hour", "day_of_year")
SENSOR_MIN_STD = (0.2, 0.4, 0.8)
HIDDEN_SIZE = 512
LAYERS = 2
DROPOUT = 0.5
EPOCHS = 60
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 0


def to_tensors(dataset):
    loader = DataLoader(dataset, batch_size=len(dataset), collate_fn=WeatherCollator(dataset.series))
    inputs, targets = next(iter(loader))
    return inputs, targets[..., : len(TARGET_VARIABLES)]


def evaluate(model, inputs, targets, means, stds):
    model.eval()
    with torch.no_grad():
        predictions = model(inputs)
    return forecast_metrics(predictions, targets, means[: len(TARGET_VARIABLES)], stds[: len(TARGET_VARIABLES)])


def train(model, inputs, targets, epochs, log=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = math.ceil(len(inputs) / BATCH_SIZE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=epochs * steps, pct_start=0.1
    )
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in torch.randperm(len(inputs), device=inputs.device).split(BATCH_SIZE):
            loss = laplace_nll(model(inputs[batch]), targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.detach()
        print(f"Epoch {epoch + 1}/{epochs}: loss={total_loss.item() / steps:.4f} {log(model) if log else ''}")
    return model


def report(name, metrics, baseline):
    score, _ = relative_mae_score(metrics, baseline)
    print(f"{name} relative MAE to 24h persistence: {score:.4f}")
    for variable, values in metrics.items():
        print(
            f"  {variable}: "
            + ", ".join(f"{key}={value:.4f}" for key, value in values.items())
            + f", persistence_mae={baseline[variable]['mae']:.4f}"
        )
    return score


def save_model_artifacts(model, model_directory, dataset, physical_min_std, scores, test_metrics):
    model_directory.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, model_directory / "model.pth")
    config = {
        "model_class": type(model).__name__,
        "lookback": model.lookback,
        "horizon": model.horizon,
        "hidden_size": model.hidden_size,
        "layers": model.layers,
        "dropout": model.dropout,
        "min_std": model.min_std.cpu().tolist(),
        "physical_min_std": physical_min_std.tolist(),
        "normalization": {"enabled": True, "means": dataset.mean.tolist(), "stds": dataset.std.tolist()},
        "channels": dataset.channels,
        "target_variables": list(TARGET_VARIABLES),
        "time_features": list(dataset.time_features),
        "derived_features": list(dataset.derived_features),
        "data_dir": DATA_DIR,
        "training": {"epochs": EPOCHS, "data": "train+validation", "seed": SEED},
        "selection_metric": "mean_relative_mae_to_24h_persistence",
        **scores,
        "test_metrics": test_metrics,
    }
    with (model_directory / "config.json").open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = WeatherDataset(
        data_dir=DATA_DIR,
        lookback_hours=LOOKBACK_HOURS,
        horizon_hours=HORIZON_HOURS,
        normalize=True,
        return_xy=True,
        time_features=TIME_FEATURES,
    )
    train_dataset, validation_dataset, test_dataset = dataset.split()
    means, stds = train_dataset.mean, train_dataset.std
    splits = {
        "train": to_tensors(train_dataset),
        "validation": to_tensors(validation_dataset),
        "test": to_tensors(test_dataset),
    }
    print(", ".join(f"{name}={len(split[0])}" for name, split in splits.items()) + " windows")
    baselines = {name: persistence_metrics([splits[name]], means, stds) for name in ("validation", "test")}
    min_std, physical_min_std = estimate_min_std([splits["train"]], stds, sensor_min_std=SENSOR_MIN_STD)
    splits = {name: tuple(tensor.to(device) for tensor in split) for name, split in splits.items()}

    def build_model():
        torch.manual_seed(SEED)
        return WeatherProbabilisticMLP(
            lookback=LOOKBACK_HOURS,
            horizon=HORIZON_HOURS,
            channels=len(train_dataset.channels),
            hidden_size=HIDDEN_SIZE,
            layers=LAYERS,
            dropout=DROPOUT,
            min_std=min_std,
            means=means,
            stds=stds,
        ).to(device)

    def validation_log(model):
        metrics = evaluate(model, *splits["validation"], means, stds)
        return f"validation_relative_mae={relative_mae_score(metrics, baselines['validation'])[0]:.4f}"

    print("Training on train split")
    model = train(build_model(), *splits["train"], EPOCHS, validation_log)
    validation_score = report("Validation", evaluate(model, *splits["validation"], means, stds), baselines["validation"])

    print("Retraining on train + validation split")
    inputs, targets = (torch.cat(tensors) for tensors in zip(splits["train"], splits["validation"]))
    model = train(build_model(), inputs, targets, EPOCHS)
    test_metrics = evaluate(model, *splits["test"], means, stds)
    test_score = report("Test", test_metrics, baselines["test"])

    model_directory = Path("models") / MODEL_FOLDER
    save_model_artifacts(
        model,
        model_directory,
        train_dataset,
        physical_min_std,
        {"validation_value": validation_score, "test_value": test_score},
        test_metrics,
    )
    print(f"Saved model to {model_directory}")
