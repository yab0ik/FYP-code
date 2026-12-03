import json

import numpy as np

from optfpga.pricing.black_scholes import call_price
from optfpga.s4a import (
    black_forward_call_over_k,
    evaluate_predictions,
    load_bloomberg_quotes,
    predict_run,
    quote_metrics,
    recover_call_over_k,
    s4a_features_and_targets,
    train_s4a_model,
)


def test_2d_forward_scaling_matches_black_scholes_oracle_to_machine_precision() -> None:
    inputs = np.array(
        [
            [99.0, 100.0, 0.04, 0.0, 0.1],
            [100.0, 100.0, 0.2, 0.05, 0.2],
            [110.0, 100.0, 1.3, 0.1, 0.6],
            [125.0, 100.0, 1.9, 0.02, 1.0],
        ],
        dtype=np.float64,
    )
    features, forward_target = s4a_features_and_targets(inputs, "2d")
    spot, strike, maturity, rate, sigma = inputs.T
    expected_forward_target = (
        np.asarray(call_price(spot, strike, maturity, rate, sigma))
        * np.exp(rate * maturity)
        / strike
    )

    np.testing.assert_allclose(
        features[:, 0],
        np.log(spot / strike) + rate * maturity,
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        features[:, 1],
        sigma * np.sqrt(maturity),
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(
        black_forward_call_over_k(features),
        expected_forward_target,
        rtol=1e-12,
        atol=0.0,
    )
    np.testing.assert_allclose(forward_target, expected_forward_target, rtol=1e-12, atol=0.0)

    recovered = recover_call_over_k(forward_target, inputs, "2d")
    oracle_call_over_k = np.asarray(call_price(spot, strike, maturity, rate, sigma)) / strike
    np.testing.assert_allclose(recovered, oracle_call_over_k, rtol=1e-12, atol=0.0)


def test_s4a_training_uses_train_only_normalization_and_predicts_c_over_k(tmp_path) -> None:
    rng = np.random.default_rng(77)
    train_inputs = np.column_stack(
        (
            rng.uniform(70.0, 130.0, 32),
            rng.uniform(70.0, 130.0, 32),
            rng.uniform(0.02, 1.8, 32),
            rng.uniform(0.0, 0.1, 32),
            rng.uniform(0.05, 0.9, 32),
        )
    )
    val_inputs = train_inputs[:8].copy()
    val_inputs[:, 0] *= 1.3
    test_inputs = train_inputs[:5]
    dataset_path = tmp_path / "tiny.npz"
    np.savez(
        dataset_path,
        X_train=train_inputs,
        X_val=val_inputs,
        X_test=test_inputs,
    )
    run_dir = tmp_path / "run"
    result = train_s4a_model(
        dataset_path,
        run_dir,
        "2d",
        [4],
        seed=42,
        epochs=1,
        batch_size=8,
    )

    training_features, _ = s4a_features_and_targets(train_inputs, "2d")
    with np.load(run_dir / "normalization.npz") as normalization:
        np.testing.assert_allclose(normalization["mean"], training_features.mean(axis=0))
        np.testing.assert_allclose(normalization["std"], training_features.std(axis=0))
    assert result["final_validation_mse"] >= 0.0
    predictions = predict_run(run_dir, test_inputs)
    assert predictions.shape == (test_inputs.shape[0],)
    assert np.all(np.isfinite(predictions))


def test_quote_metrics_include_short_expiries_outside_original_domain() -> None:
    quotes = np.array(
        [
            [100.0, 100.0, 16 / 365, 0.05, 0.2, 1.0, 2.0],
            [110.0, 100.0, 29 / 365, 0.05, 0.4, 8.0, 10.0],
        ],
        dtype=np.float64,
    )
    oracle = np.asarray(
        call_price(
            quotes[:, 0], quotes[:, 1], quotes[:, 2], quotes[:, 3], quotes[:, 4]
        )
    ) / quotes[:, 1]
    market_price = oracle * quotes[:, 1]
    quotes[:, 5] = market_price - 0.5
    quotes[:, 6] = market_price + 0.5
    original_bounds = {
        "S": [50.0, 150.0],
        "K": [50.0, 150.0],
        "T": [0.1, 2.0],
        "r": [0.0, 0.1],
        "sigma": [0.05, 0.6],
    }

    metrics = quote_metrics(oracle, quotes, original_bounds)

    assert metrics["in_range"]["count"] == 0
    assert metrics["expiries"]["16_day"]["count"] == 1
    assert metrics["expiries"]["29_day"]["count"] == 1
    assert metrics["expiries"]["16_day"]["half_spread_pass_rate"] == 1.0
    assert metrics["expiries"]["29_day"]["half_spread_pass_rate"] == 1.0


def test_empty_expiry_regime_serializes_as_json_null() -> None:
    inputs = np.array([[100.0, 100.0, 1.0, 0.05, 0.2]])
    prediction = np.asarray(call_price(100.0, 100.0, 1.0, 0.05, 0.2)) / 100.0

    metrics = evaluate_predictions(np.array([prediction]), inputs)

    assert metrics["regimes"]["T_lt_0.1"]["count"] == 0
    assert metrics["regimes"]["T_lt_0.1"]["mae"] is None
    json.dumps(metrics, allow_nan=False)


def test_quote_loader_reads_effective_spot_csv_column(tmp_path) -> None:
    path = tmp_path / "quotes.csv"
    path.write_text(
        "S_eff,K,T,r,sigma,bid,ask\n"
        "7399,7400,0.5,0.045,0.2,100,101\n",
        encoding="utf-8",
    )

    quotes = load_bloomberg_quotes(path)

    assert quotes.shape == (1, 7)
    np.testing.assert_array_equal(quotes[0, :5], [7399, 7400, 0.5, 0.045, 0.2])
