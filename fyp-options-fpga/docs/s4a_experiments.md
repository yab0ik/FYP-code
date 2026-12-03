# S4a experiments

The S4a runner creates a widened 4D Black-Scholes dataset, trains the widened
4D models and original/widened 2D ablations, and writes synthetic, stress, and
Bloomberg comparison metrics:

```powershell
python scripts\run_s4a.py --baseline-run artifacts\b2_final --bloomberg-csv bloomberg_data\spx_2078_benchmark.csv
```

The frozen baseline directory must contain the seed-44 `[64, 64, 64]` 4D
checkpoint, training-only normalization, `config.yaml`, and `history.json`. A
parent directory containing seed-run directories is also accepted. The quote CSV defaults to `bloomberg_data/spx_2078_benchmark.csv` (licensed, gitignored) and must contain these
required numeric columns: `S_eff,K,T,r,sigma,bid,ask`, where `S_eff` is
the parity-derived dividend-adjusted spot, maturity is in years, rates are
continuously compounded, volatility is decimal, and prices are in raw SPX
index points. Each row is a call quote. The runner checks that the file
contains 2,078 rows. Predictions use `S_eff/K` and are converted back to index
points by multiplying `C/K` by the original strike.

The widened dataset is generated from `configs/s4a_widened.yaml` into
`artifacts/s4a_widened_4d/`; each split has its own child RNG stream spawned
from seed 44. Normalization is fit only on each model's training features.
Every neural model uses Adam with learning rate 0.001, cosine annealing over
300 epochs, batch size 256, and the specified seed. The 2D model trains on
Black's forward-scaled call target, then converts predictions back to `C/K`
before validation and evaluation.

The summary and machine-readable comparison are written to
`artifacts/s4a_2d_ablation/s4a_summary.md`,
`artifacts/s4a_2d_ablation/s4a_metrics.json`, and
`artifacts/s4a_2d_ablation/s4a_metrics.csv`. The two plots are saved under
`artifacts/s4a_plots/`. Synthetic test and stress reports include C/K MAE,
RMSE, p99.9, maximum absolute error, and the `T < 0.1` / `T >= 0.1` split.
Bloomberg reports C/K error against the analytical pricing oracle, midpoint
price MAE, and the fraction within half the bid-ask spread. Expiry summaries
select quotes whose maturity rounds to 16 or 29 days and include those quotes
even when they are outside the original training domain.

The 2D MAC counts are 304 for `[16, 16]` and 1,120 for `[32, 32]`; the
`[64, 64, 64]` 4D reference is 8,512. Decision Gate 0 passes only if the
2D model's mean final-epoch validation MSE is no more than 1.25 times its
same-domain 4D reference and its MAC count is at most 2,128.
