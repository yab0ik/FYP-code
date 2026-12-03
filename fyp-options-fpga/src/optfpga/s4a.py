"""Reusable data, model, and evaluation helpers for the S4a experiments."""

import csv
import json
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import norm
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from optfpga.data.generate_dataset import ParameterBounds, sample_features
from optfpga.nn.model import MLP
from optfpga.pricing.black_scholes import call_price

Representation = Literal["4d", "2d"]
QUOTE_COLUMNS = ("S_eff", "K", "T", "r", "sigma", "bid", "ask")


def s4a_features_and_targets(
    inputs: NDArray[np.floating],
    representation: Representation,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Create model inputs and targets from rows of (S, K, T, r, sigma)."""
    full_inputs = np.asarray(inputs, dtype=np.float64)
    if full_inputs.ndim != 2 or full_inputs.shape[1] != 5:
        raise ValueError("inputs must have shape (N, 5)")
    spot, strike, maturity, rate, sigma = full_inputs.T
    call_over_k = np.asarray(
        call_price(spot, strike, maturity, rate, sigma), dtype=np.float64
    ) / strike
    if representation == "4d":
        features = np.column_stack((spot / strike, maturity, rate, sigma))
        targets = call_over_k
    elif representation == "2d":
        features = np.column_stack(
            (
                np.log(spot / strike) + rate * maturity,
                sigma * np.sqrt(maturity),
            )
        )
        targets = call_over_k * np.exp(rate * maturity)
    else:
        raise ValueError("representation must be '4d' or '2d'")
    return features, targets


def recover_call_over_k(
    predictions: NDArray[np.floating],
    inputs: NDArray[np.floating],
    representation: Representation,
) -> NDArray[np.float64]:
    """Convert model outputs to the common undiscounted C/K comparison scale."""
    outputs = np.asarray(predictions, dtype=np.float64).reshape(-1)
    full_inputs = np.asarray(inputs, dtype=np.float64)
    if outputs.size != full_inputs.shape[0]:
        raise ValueError("predictions must have one value per input row")
    if representation == "4d":
        return outputs
    if representation == "2d":
        return outputs * np.exp(-full_inputs[:, 3] * full_inputs[:, 2])
    raise ValueError("representation must be '4d' or '2d'")


def black_forward_call_over_k(
    two_dimensional_features: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Evaluate the forward call identity from (ln(F/K), sigma*sqrt(T))."""
    features = np.asarray(two_dimensional_features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != 2:
        raise ValueError("2D features must have shape (N, 2)")
    log_forward_moneyness, volatility_time = features.T
    if np.any(volatility_time <= 0):
        raise ValueError("sigma*sqrt(T) must be positive")
    d1 = log_forward_moneyness / volatility_time + volatility_time / 2.0
    d2 = d1 - volatility_time
    return (
        np.exp(log_forward_moneyness) * norm.cdf(d1) - norm.cdf(d2)
    ).astype(np.float64)


def error_metrics(
    errors: NDArray[np.floating],
) -> dict[str, float | None]:
    """Summarize absolute errors with the S4a reporting metrics."""
    absolute = np.abs(np.asarray(errors, dtype=np.float64).reshape(-1))
    if absolute.size == 0:
        return {name: None for name in ("mae", "rmse", "p99_9", "max")}
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(absolute**2))),
        "p99_9": float(np.percentile(absolute, 99.9)),
        "max": float(np.max(absolute)),
    }


def evaluate_predictions(
    predicted_call_over_k: NDArray[np.floating],
    inputs: NDArray[np.floating],
) -> dict[str, Any]:
    """Evaluate C/K errors overall and split by the short-dated expiry boundary."""
    full_inputs = np.asarray(inputs, dtype=np.float64)
    predictions = np.asarray(predicted_call_over_k, dtype=np.float64).reshape(-1)
    if full_inputs.shape != (predictions.size, 5):
        raise ValueError("inputs must have shape (N, 5) matching predictions")
    _, target = s4a_features_and_targets(full_inputs, "4d")
    errors = predictions - target
    short_dated = full_inputs[:, 2] < 0.1
    return {
        "count": int(errors.size),
        "call_over_K": error_metrics(errors),
        "regimes": {
            "T_lt_0.1": {
                "count": int(np.count_nonzero(short_dated)),
                **error_metrics(errors[short_dated]),
            },
            "T_gte_0.1": {
                "count": int(np.count_nonzero(~short_dated)),
                **error_metrics(errors[~short_dated]),
            },
        },
    }


def generate_s4a_dataset(
    output_path: str | Path,
    config_path: str | Path,
) -> Path:
    """Generate an experiment dataset using the configured independent split RNGs."""
    from optfpga.data.generate_dataset import generate_and_save_dataset

    return generate_and_save_dataset(
        output_path=output_path,
        config_path=config_path,
    )


def set_s4a_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_s4a_model(
    dataset_path: str | Path,
    run_dir: str | Path,
    representation: Representation,
    hidden_sizes: list[int],
    seed: int,
    *,
    epochs: int = 300,
    batch_size: int = 256,
    learning_rate: float = 0.001,
) -> dict[str, Any]:
    """Fit one seeded model; feature statistics use the training split only."""
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    torch.set_num_threads(1)
    set_s4a_seed(seed)
    with np.load(dataset_path) as data:
        train_inputs = data["X_train"].astype(np.float64)
        val_inputs = data["X_val"].astype(np.float64)
    train_features, train_targets = s4a_features_and_targets(train_inputs, representation)
    val_features, _ = s4a_features_and_targets(val_inputs, representation)
    _, val_call_over_k = s4a_features_and_targets(val_inputs, "4d")
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    if np.any(std <= 0):
        raise ValueError("training feature standard deviations must be positive")

    train_x = ((train_features - mean) / std).astype(np.float32)
    val_x = ((val_features - mean) / std).astype(np.float32)
    train_y = train_targets.reshape(-1, 1).astype(np.float32)
    model = MLP(train_x.shape[1], hidden_sizes, "relu")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_tensor = torch.from_numpy(val_x)
    train_losses: list[float] = []
    val_losses: list[float] = []
    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_x)
            seen += len(batch_x)
        model.eval()
        with torch.no_grad():
            val_predictions = model(val_tensor).numpy().reshape(-1).astype(np.float64)
        val_call_over_k_prediction = recover_call_over_k(
            val_predictions, val_inputs, representation
        )
        val_loss = float(np.mean((val_call_over_k_prediction - val_call_over_k) ** 2))
        train_losses.append(total_loss / seen)
        val_losses.append(val_loss)
        scheduler.step()

    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": train_x.shape[1],
            "hidden_sizes": hidden_sizes,
            "activation": "relu",
        },
        output / "model.pt",
    )
    np.savez(output / "normalization.npz", mean=mean, std=std)
    result = {
        "representation": representation,
        "hidden_sizes": hidden_sizes,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "final_validation_mse": val_losses[-1],
        "train_losses": train_losses,
        "validation_losses": val_losses,
    }
    (output / "run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def predict_run(
    run_dir: str | Path,
    inputs: NDArray[np.floating],
    *,
    chunk_size: int = 65_536,
) -> NDArray[np.float64]:
    """Predict C/K for either S4a representation using saved training normalization."""
    run_path = Path(run_dir)
    checkpoint = torch.load(run_path / "model.pt", map_location="cpu", weights_only=True)
    run_config_path = run_path / "run.json"
    if run_config_path.exists():
        representation: Representation = json.loads(
            run_config_path.read_text(encoding="utf-8")
        )["representation"]
    else:
        representation = "4d"
    features, _ = s4a_features_and_targets(inputs, representation)
    with np.load(run_path / "normalization.npz") as normalization:
        if "mean" in normalization:
            mean = normalization["mean"].astype(np.float64)
            std = normalization["std"].astype(np.float64)
        else:
            mean = normalization["X_reduced_mean"].astype(np.float64)
            std = normalization["X_reduced_std"].astype(np.float64)
    model = MLP(checkpoint["input_size"], checkpoint["hidden_sizes"], checkpoint["activation"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    output: list[np.ndarray] = []
    normalized = ((features - mean) / std).astype(np.float32)
    with torch.no_grad():
        for start in range(0, normalized.shape[0], chunk_size):
            batch = torch.from_numpy(normalized[start : start + chunk_size])
            output.append(model(batch).numpy().reshape(-1).astype(np.float64))
    raw_predictions = np.concatenate(output)
    return recover_call_over_k(raw_predictions, inputs, representation)


def generate_stress_inputs(
    bounds: dict[str, list[float]],
    sample_count: int,
    seed: int,
) -> NDArray[np.float64]:
    """Generate a deterministic uniform stress set in the specified input domain."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    sampler_bounds = ParameterBounds(
        S_min=float(bounds["S"][0]),
        S_max=float(bounds["S"][1]),
        K_min=float(bounds["K"][0]),
        K_max=float(bounds["K"][1]),
        T_min=float(bounds["T"][0]),
        T_max=float(bounds["T"][1]),
        r_min=float(bounds["r"][0]),
        r_max=float(bounds["r"][1]),
        sigma_min=float(bounds["sigma"][0]),
        sigma_max=float(bounds["sigma"][1]),
    )
    return sample_features(sample_count, np.random.default_rng(seed), sampler_bounds)


def load_bloomberg_quotes(path: str | Path) -> NDArray[np.float64]:
    """Read canonical call quote CSV columns S_eff,K,T,r,sigma,bid,ask."""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or any(name not in reader.fieldnames for name in QUOTE_COLUMNS):
            raise ValueError(
                "Bloomberg CSV must contain columns: " + ", ".join(QUOTE_COLUMNS)
            )
        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                values = [float(row[name]) for name in QUOTE_COLUMNS]
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric Bloomberg quote on line {line_number}") from error
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite Bloomberg quote on line {line_number}")
            if values[5] < 0 or values[6] < values[5]:
                raise ValueError(f"Invalid bid/ask market on line {line_number}")
            rows.append(values)
    if not rows:
        raise ValueError("Bloomberg quote CSV contains no quotes")
    quotes = np.asarray(rows, dtype=np.float64)
    if np.any(quotes[:, [0, 1, 2, 4]] <= 0):
        raise ValueError("S, K, T, and sigma must be positive in Bloomberg quotes")
    return quotes


def quote_metrics(
    predictions: NDArray[np.floating],
    quotes: NDArray[np.floating],
    bounds: dict[str, list[float]],
) -> dict[str, Any]:
    """Report in-domain C/K and market-mid errors and half-spread pass rates."""
    rows = np.asarray(quotes, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if rows.shape != (pred.size, 7):
        raise ValueError("quotes must have shape (N, 7) matching predictions")
    moneyness = rows[:, 0] / rows[:, 1]
    minimum_moneyness = bounds["S"][0] / bounds["K"][1]
    maximum_moneyness = bounds["S"][1] / bounds["K"][0]
    within = (
        (moneyness >= minimum_moneyness)
        & (moneyness <= maximum_moneyness)
        & (rows[:, 2] >= bounds["T"][0])
        & (rows[:, 2] <= bounds["T"][1])
        & (rows[:, 3] >= bounds["r"][0])
        & (rows[:, 3] <= bounds["r"][1])
        & (rows[:, 4] >= bounds["sigma"][0])
        & (rows[:, 4] <= bounds["sigma"][1])
    )
    midpoint = (rows[:, 5] + rows[:, 6]) / 2.0
    spread = rows[:, 6] - rows[:, 5]
    abs_mid_error = np.abs(pred * rows[:, 1] - midpoint)

    def summary(mask: NDArray[np.bool_]) -> dict[str, Any]:
        if not np.any(mask):
            return {
                "count": 0,
                "call_over_K": error_metrics(np.array([])),
                "mid_price_mae": None,
                "half_spread_pass_rate": None,
            }
        oracle = np.asarray(
            call_price(rows[mask, 0], rows[mask, 1], rows[mask, 2], rows[mask, 3], rows[mask, 4]),
            dtype=np.float64,
        ) / rows[mask, 1]
        ck_metrics = error_metrics(pred[mask] - oracle)
        return {
            "count": int(np.count_nonzero(mask)),
            "call_over_K": ck_metrics,
            "mid_price_mae": float(np.mean(abs_mid_error[mask])),
            "half_spread_pass_rate": float(np.mean(abs_mid_error[mask] <= spread[mask] / 2.0)),
        }

    expiries = np.rint(rows[:, 2] * 365.0).astype(int)
    return {
        "total_quotes": int(rows.shape[0]),
        "in_range": summary(within),
        "expiries": {
            "16_day": summary(expiries == 16),
            "29_day": summary(expiries == 29),
        },
    }


def mac_operations(input_size: int, hidden_sizes: list[int]) -> int:
    """Count multiply-accumulates in the dense layers (biases excluded)."""
    widths = [input_size, *hidden_sizes, 1]
    return sum(left * right for left, right in zip(widths, widths[1:]))
