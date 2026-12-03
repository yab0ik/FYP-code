"""Run the reproducible S4a widened-domain and 2D-input experiments."""

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from optfpga.s4a import (  # noqa: E402
    Representation,
    evaluate_predictions,
    generate_s4a_dataset,
    generate_stress_inputs,
    load_bloomberg_quotes,
    mac_operations,
    predict_run,
    quote_metrics,
    train_s4a_model,
)


SEEDS = (42, 43, 44)
BASELINE_SEED = 44
STRESS_SEED = 20_261_203
BASELINE_HIDDEN_SIZES = [64, 64, 64]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metadata(dataset_path: Path) -> dict[str, Any]:
    return _read_json(dataset_path.with_name(f"{dataset_path.stem}_metadata.json"))


def _ensure_dataset(path: Path, config_path: Path) -> dict[str, Any]:
    if not path.exists():
        generate_s4a_dataset(path, config_path)
    metadata = _metadata(path)
    with path.open("rb") as file:
        # Loading the archive here also catches incomplete/corrupt generated files.
        with np.load(file) as data:
            expected = metadata["split_sizes"]
            for split in ("train", "val", "test"):
                if data[f"X_{split}"].shape[0] != expected[split]:
                    raise ValueError(f"{path} has an unexpected {split} split size")
    configured = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if metadata["bounds"] != configured["input_ranges"]:
        raise ValueError(f"{path} bounds do not match {config_path}")
    return metadata


def _baseline_runs(path: Path) -> list[Path]:
    if (path / "model.pt").is_file():
        candidates = [path]
    elif path.is_dir():
        candidates = sorted(child for child in path.iterdir() if (child / "model.pt").is_file())
    else:
        candidates = []
    if not candidates:
        raise FileNotFoundError(f"No baseline model.pt found in {path}")
    baseline_runs: list[Path] = []
    for candidate in candidates:
        checkpoint = torch.load(candidate / "model.pt", map_location="cpu", weights_only=True)
        if checkpoint["input_size"] == 4 and checkpoint["hidden_sizes"] == BASELINE_HIDDEN_SIZES:
            config_path = candidate / "config.yaml"
            if config_path.is_file():
                run_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
                run_seed = run_config.get("nn", {}).get("seed")
            else:
                run_seed = (
                    BASELINE_SEED
                    if candidate.name.endswith(f"seed_{BASELINE_SEED}")
                    else None
                )
            if run_seed == BASELINE_SEED:
                baseline_runs.append(candidate)
    if not baseline_runs:
        raise ValueError(
            f"No seed-{BASELINE_SEED} [64, 64, 64] 4D checkpoint found in {path}"
        )
    for candidate in baseline_runs:
        if not (candidate / "normalization.npz").is_file():
            raise FileNotFoundError(f"Missing baseline normalization: {candidate}")
    return baseline_runs


def _baseline_validation_mse(run_dir: Path) -> float:
    history_path = run_dir / "history.json"
    if not history_path.exists():
        raise FileNotFoundError(f"Missing baseline validation history: {history_path}")
    history = _read_json(history_path)
    losses = history.get("validation_losses")
    if not isinstance(losses, list) or not losses:
        raise ValueError(f"Invalid validation history: {history_path}")
    return float(losses[-1])


def _training_result(
    dataset: Path,
    output_dir: Path,
    representation: Representation,
    hidden_sizes: list[int],
    seed: int,
) -> dict[str, Any]:
    if (output_dir / "run.json").exists():
        saved = _read_json(output_dir / "run.json")
        requested = {
            "representation": representation,
            "hidden_sizes": hidden_sizes,
            "seed": seed,
            "epochs": 300,
            "batch_size": 256,
            "learning_rate": 0.001,
        }
        if any(saved.get(key) != value for key, value in requested.items()):
            raise ValueError(f"Existing run configuration differs: {output_dir}")
        if not (output_dir / "model.pt").exists():
            raise FileNotFoundError(f"Run metadata exists without a model: {output_dir}")
        return saved
    return train_s4a_model(
        dataset,
        output_dir,
        representation,
        hidden_sizes,
        seed,
        epochs=300,
        batch_size=256,
        learning_rate=0.001,
    )


def _train_job(
    job: tuple[str, str, Representation, list[int], Path, Path, int],
) -> tuple[str, dict[str, Any]]:
    label, domain, representation, hidden, run_root, dataset, seed = job
    run_dir = run_root / f"{domain}_{'-'.join(map(str, hidden))}_seed_{seed}"
    training = _training_result(
        dataset, run_dir, representation, hidden, seed
    )
    return label, {
        "run_dir": run_dir,
        "domain": domain,
        "training": training,
        "final_validation_mse": float(training["final_validation_mse"]),
    }


def _average(records: list[dict[str, Any]], *keys: str) -> float:
    values = [record for record in records]
    for key in keys:
        values = [value[key] for value in values]
    return float(np.mean(values))


def _save_json(path: Path, result: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _summary_row(
    label: str,
    domain: str,
    representation: str,
    hidden_sizes: list[int],
    records: list[dict[str, Any]],
    baseline_validation: float,
) -> dict[str, Any]:
    input_size = 4 if representation == "4d" else 2
    validation_mse = _average(records, "final_validation_mse")
    test_mae = _average(records, "test", "call_over_K", "mae")
    test_max = _average(records, "test", "call_over_K", "max")
    stress_mae = _average(records, "stress", "call_over_K", "mae")
    stress_max = _average(records, "stress", "call_over_K", "max")
    in_range_count = int(round(_average(records, "bloomberg", "in_range", "count")))
    gate_ratio = validation_mse / baseline_validation
    return {
        "model": label,
        "training_domain": domain,
        "hidden_sizes": "-".join(str(size) for size in hidden_sizes),
        "parameters": sum(
            left * right + right
            for left, right in zip([input_size, *hidden_sizes], [*hidden_sizes, 1])
        ),
        "macs": mac_operations(input_size, hidden_sizes),
        "mean_final_validation_mse": validation_mse,
        "validation_mse_ratio_to_4d_baseline": gate_ratio,
        "decision_gate_0_pass": bool(
            representation == "2d"
            and mac_operations(input_size, hidden_sizes) <= 2128
            and gate_ratio <= 1.25
        ),
        "test_domain": domain,
        "test_call_over_K_mae": test_mae,
        "test_call_over_K_rmse": _average(records, "test", "call_over_K", "rmse"),
        "test_call_over_K_p99_9": _average(records, "test", "call_over_K", "p99_9"),
        "test_call_over_K_max": test_max,
        "stress_sample_count": records[0]["stress_sample_count"],
        "stress_call_over_K_mae": stress_mae,
        "stress_call_over_K_rmse": _average(records, "stress", "call_over_K", "rmse"),
        "stress_call_over_K_p99_9": _average(records, "stress", "call_over_K", "p99_9"),
        "stress_call_over_K_max": stress_max,
        "bloomberg_in_range_count": in_range_count,
        "bloomberg_in_range_call_over_K_mae": _average(
            records, "bloomberg", "in_range", "call_over_K", "mae"
        ),
        "bloomberg_in_range_mid_price_mae": _average(
            records, "bloomberg", "in_range", "mid_price_mae"
        ),
        "bloomberg_in_range_half_spread_pass_rate": _average(
            records, "bloomberg", "in_range", "half_spread_pass_rate"
        ),
        "bloomberg_16d_mid_price_mae": _average(
            records, "bloomberg", "expiries", "16_day", "mid_price_mae"
        ),
        "bloomberg_16d_half_spread_pass_rate": _average(
            records, "bloomberg", "expiries", "16_day", "half_spread_pass_rate"
        ),
        "bloomberg_29d_mid_price_mae": _average(
            records, "bloomberg", "expiries", "29_day", "mid_price_mae"
        ),
        "bloomberg_29d_half_spread_pass_rate": _average(
            records, "bloomberg", "expiries", "29_day", "half_spread_pass_rate"
        ),
    }


def _plot_error_vs_volatility(
    output: Path,
    groups: dict[str, list[dict[str, Any]]],
    dataset_paths: dict[str, Path],
) -> None:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for label, records in groups.items():
        domain = records[0]["domain"]
        with np.load(dataset_paths[domain]) as data:
            inputs = data["X_test"].astype(np.float64)
        predictions = np.mean(
            [predict_run(record["run_dir"], inputs) for record in records], axis=0
        )
        target = records[0]["test_target"]
        volatility_time = inputs[:, 4] * np.sqrt(inputs[:, 2])
        axis.scatter(
            volatility_time,
            np.abs(predictions - target),
            s=5,
            alpha=0.22,
            rasterized=True,
            label=label,
        )
    axis.set_xlabel(r"Volatility-time $\sigma\sqrt{T}$")
    axis.set_ylabel("Absolute C/K error")
    axis.set_title("S4a held-out error vs volatility-time")
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_expiry_comparison(output: Path, summary_rows: list[dict[str, Any]]) -> None:
    selected = [
        row for row in summary_rows
        if row["model"] in ("64-64-64 4D baseline", "64-64-64 4D widened")
    ]
    labels = [row["model"] for row in selected]
    positions = np.arange(len(labels))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for axis, measure, title, ylabel in (
        (axes[0], "mid_price_mae", "SPX expiry midpoint error", "Absolute price MAE"),
        (axes[1], "half_spread_pass_rate", "Within half bid-ask spread", "Pass rate"),
    ):
        for offset, expiry in zip((-0.18, 0.18), ("16d", "29d")):
            key = f"bloomberg_{expiry}_{measure}"
            axis.bar(positions + offset, [row[key] for row in selected], 0.34, label=expiry)
        axis.set_xticks(positions, labels, rotation=15, ha="right")
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def run_experiments(
    baseline_path: Path,
    bloomberg_csv: Path,
    stress_samples: int,
) -> list[dict[str, Any]]:
    artifacts = PROJECT_ROOT / "artifacts"
    wide_root = artifacts / "s4a_widened_4d"
    ablation_root = artifacts / "s4a_2d_ablation"
    plot_root = artifacts / "s4a_plots"
    for output_dir in (wide_root, ablation_root, plot_root):
        output_dir.mkdir(parents=True, exist_ok=True)
    if baseline_path.resolve() in (wide_root.resolve(), ablation_root.resolve(), plot_root.resolve()):
        raise ValueError("S4a outputs cannot be written over the frozen baseline")

    original_config = PROJECT_ROOT / "configs" / "s4a_original.yaml"
    wide_config = PROJECT_ROOT / "configs" / "s4a_widened.yaml"
    original_dataset = PROJECT_ROOT / "data" / "black_scholes_dataset.npz"
    wide_dataset = wide_root / "dataset.npz"
    if not original_dataset.is_file():
        raise FileNotFoundError(f"Original-domain dataset not found: {original_dataset}")
    original_metadata = _metadata(original_dataset)
    wide_metadata = _ensure_dataset(wide_dataset, wide_config)
    original_bounds = original_metadata["bounds"]
    wide_bounds = wide_metadata["bounds"]
    baseline_runs = _baseline_runs(baseline_path)
    quotes = load_bloomberg_quotes(bloomberg_csv)
    if quotes.shape[0] != 2078:
        raise ValueError(f"Expected 2,078 Bloomberg quotes, found {quotes.shape[0]}")

    datasets = {"original": original_dataset, "widened": wide_dataset}
    bounds = {"original": original_bounds, "widened": wide_bounds}
    stress = {
        domain: generate_stress_inputs(
            bounds[domain], stress_samples, STRESS_SEED + (domain == "widened")
        )
        for domain in ("original", "widened")
    }
    definitions: list[tuple[str, str, Representation, list[int], Path]] = [
        ("16-16 2D original", "original", "2d", [16, 16], ablation_root / "runs"),
        ("32-32 2D original", "original", "2d", [32, 32], ablation_root / "runs"),
        ("16-16 2D widened", "widened", "2d", [16, 16], ablation_root / "runs"),
        ("32-32 2D widened", "widened", "2d", [32, 32], ablation_root / "runs"),
        ("64-64-64 4D widened", "widened", "4d", [64, 64, 64], wide_root / "runs"),
    ]
    groups: dict[str, list[dict[str, Any]]] = {
        label: [] for label, _, _, _, _ in definitions
    }
    jobs = [
        (label, domain, representation, hidden, run_root, datasets[domain], seed)
        for label, domain, representation, hidden, run_root in definitions
        for seed in SEEDS
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_train_job, job): job for job in jobs}
        for future in as_completed(futures):
            label, record = future.result()
            groups[label].append(record)
            print(
                f"Completed training: {label}, seed "
                f"{record['training']['seed']}",
                flush=True,
            )
    for group in groups.values():
        group.sort(key=lambda record: record["training"]["seed"])

    baseline_group: list[dict[str, Any]] = []
    for run_dir in baseline_runs:
        baseline_group.append(
            {
                "run_dir": run_dir,
                "domain": "original",
                "training": {"final_validation_mse": _baseline_validation_mse(run_dir)},
                "final_validation_mse": _baseline_validation_mse(run_dir),
            }
        )
    groups["64-64-64 4D baseline"] = baseline_group

    evaluated_groups: dict[str, list[dict[str, Any]]] = {}
    for label, group in groups.items():
        evaluated: list[dict[str, Any]] = []
        for record in group:
            domain = record["domain"]
            with np.load(datasets[domain]) as data:
                test_inputs = data["X_test"].astype(np.float64)
                test_target = data["call_over_K_test"].astype(np.float64)
            test_prediction = predict_run(record["run_dir"], test_inputs)
            stress_prediction = predict_run(record["run_dir"], stress[domain])
            quote_prediction = predict_run(record["run_dir"], quotes[:, :5])
            result = {
                **record,
                "test": evaluate_predictions(test_prediction, test_inputs),
                "stress": evaluate_predictions(stress_prediction, stress[domain]),
                "stress_sample_count": stress_samples,
                "bloomberg": quote_metrics(quote_prediction, quotes, bounds[domain]),
                "test_target": test_target,
            }
            evaluated.append(result)
            if label == "64-64-64 4D baseline":
                metric_path = (
                    ablation_root
                    / "baseline_metrics"
                    / f"seed_{record['training'].get('seed', BASELINE_SEED)}.json"
                )
            else:
                metric_path = record["run_dir"] / "s4a_metrics.json"
            _save_json(
                metric_path,
                {
                    "domain": domain,
                    "test": result["test"],
                    "stress": result["stress"],
                    "stress_seed": STRESS_SEED + (domain == "widened"),
                    "bloomberg": result["bloomberg"],
                },
            )
        evaluated_groups[label] = evaluated

    original_baseline_val = _average(baseline_group, "final_validation_mse")
    widened_4d_val = _average(evaluated_groups["64-64-64 4D widened"], "final_validation_mse")
    rows = [
        _summary_row(
            "64-64-64 4D baseline",
            "original",
            "4d",
            BASELINE_HIDDEN_SIZES,
            evaluated_groups["64-64-64 4D baseline"],
            original_baseline_val,
        ),
        _summary_row(
            "64-64-64 4D widened",
            "widened",
            "4d",
            BASELINE_HIDDEN_SIZES,
            evaluated_groups["64-64-64 4D widened"],
            widened_4d_val,
        ),
    ]
    for label in (
        "16-16 2D original",
        "32-32 2D original",
        "16-16 2D widened",
        "32-32 2D widened",
    ):
        reference_val = original_baseline_val if "original" in label else widened_4d_val
        hidden = [int(value) for value in label.split()[0].split("-")]
        rows.append(
            _summary_row(
                label,
                "original" if "original" in label else "widened",
                "2d",
                hidden,
                evaluated_groups[label],
                reference_val,
            )
        )

    _save_json(ablation_root / "s4a_metrics.json", rows)
    csv_path = ablation_root / "s4a_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    table_header = (
        "| Model | Domain | Params | MACs | Final val MSE | Gate 0 | "
        "Test C/K MAE/RMSE/p99.9/max | 1M stress C/K MAE/RMSE/p99.9/max | "
        "SPX in-range mid-MAE/pass | 16d mid-MAE/pass | 29d mid-MAE/pass |"
    )
    markdown = [
        "# S4a experiment comparison",
        "",
        "All synthetic errors are on the common C/K scale. Newly trained models are means "
        "across seeds 42, 43, and 44; the frozen 4D baseline is seed 44. "
        "Bloomberg in-range results use each training domain's configured bounds. Expiry rows "
        "include all quotes at the nearest integer 16/29-day maturity, including out-of-domain "
        "quotes. Decision Gate 0 requires a 2D model to be within 1.25x the corresponding 4D "
        "domain reference validation MSE and use at most 2,128 MACs.",
        "",
        table_header,
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['model']} | {row['training_domain']} | {row['parameters']} | "
            f"{row['macs']} | {row['mean_final_validation_mse']:.8g} | "
            f"{'PASS' if row['decision_gate_0_pass'] else 'FAIL'} "
            f"({row['validation_mse_ratio_to_4d_baseline']:.3f}x) | "
            f"{row['test_call_over_K_mae']:.6g}/{row['test_call_over_K_rmse']:.6g}/"
            f"{row['test_call_over_K_p99_9']:.6g}/{row['test_call_over_K_max']:.6g} | "
            f"{row['stress_call_over_K_mae']:.6g}/{row['stress_call_over_K_rmse']:.6g}/"
            f"{row['stress_call_over_K_p99_9']:.6g}/{row['stress_call_over_K_max']:.6g} | "
            f"{row['bloomberg_in_range_mid_price_mae']:.5g}/"
            f"{row['bloomberg_in_range_half_spread_pass_rate']:.3%} | "
            f"{row['bloomberg_16d_mid_price_mae']:.5g}/"
            f"{row['bloomberg_16d_half_spread_pass_rate']:.3%} | "
            f"{row['bloomberg_29d_mid_price_mae']:.5g}/"
            f"{row['bloomberg_29d_half_spread_pass_rate']:.3%} |"
        )
    regime_table = [
        "",
        "## Widened 4D regime breakdown",
        "",
        "| Evaluation set | T regime | Count | C/K MAE | C/K RMSE | C/K p99.9 | C/K max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for evaluation_set in ("test", "stress"):
        for regime, title in (("T_lt_0.1", "T < 0.1"), ("T_gte_0.1", "T >= 0.1")):
            subset = [record[evaluation_set]["regimes"][regime] for record in evaluated_groups["64-64-64 4D widened"]]
            regime_table.append(
                f"| {evaluation_set} | {title} | {int(round(_average(subset, 'count')))} | "
                f"{_average(subset, 'mae'):.6g} | {_average(subset, 'rmse'):.6g} | "
                f"{_average(subset, 'p99_9'):.6g} | {_average(subset, 'max'):.6g} |"
            )
    markdown.extend(regime_table)
    markdown.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Widened dataset: 80,000/10,000/10,000 samples; split RNG streams spawned "
            f"from seed 44; bounds in `{wide_dataset}` metadata.",
            f"- Training seeds: {', '.join(map(str, SEEDS))}; Adam, cosine annealing over 300 "
            "epochs, batch size 256, learning rate 0.001.",
            f"- Stress seed: {STRESS_SEED} (original domain) and {STRESS_SEED + 1} (widened), "
            f"{stress_samples:,} samples each.",
            f"- Source quote rows: {quotes.shape[0]}; source CSV: `{bloomberg_csv}`.",
        ]
    )
    (ablation_root / "s4a_summary.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    _plot_error_vs_volatility(
        plot_root / "error_vs_sigma_sqrt_T.png",
        evaluated_groups,
        datasets,
    )
    _plot_expiry_comparison(plot_root / "spx_expiry_comparison.png", rows)
    _save_json(
        wide_root / "experiment_metadata.json",
        {
            "dataset": str(wide_dataset),
            "bounds": wide_bounds,
            "split_sizes": wide_metadata["split_sizes"],
            "split_seeds": wide_metadata["split_seeds"],
            "model_seeds": list(SEEDS),
            "baseline_seed": BASELINE_SEED,
            "baseline_runs": [str(path) for path in baseline_runs],
            "stress_seed": STRESS_SEED + 1,
            "stress_samples": stress_samples,
        },
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-run",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "b2_final",
        help="Frozen seed-44 [64,64,64] baseline directory or its parent.",
    )
    parser.add_argument(
        "--bloomberg-csv",
        type=Path,
        default=PROJECT_ROOT / "bloomberg_data" / "spx_2078_benchmark.csv",
        help="Canonical OMON CSV with S_eff,K,T,r,sigma,bid,ask columns.",
    )
    parser.add_argument("--stress-samples", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.stress_samples <= 0:
        parser.error("--stress-samples must be positive")
    baseline_path = args.baseline_run
    if not baseline_path.is_absolute():
        baseline_path = PROJECT_ROOT / baseline_path
    quote_path = args.bloomberg_csv
    if not quote_path.is_absolute():
        quote_path = PROJECT_ROOT / quote_path
    results = run_experiments(baseline_path, quote_path, args.stress_samples)
    print(f"Completed S4a. Summary contains {len(results)} model/domain rows.")
    print(f"Summary: {PROJECT_ROOT / 'artifacts' / 's4a_2d_ablation' / 's4a_summary.md'}")


if __name__ == "__main__":
    main()
