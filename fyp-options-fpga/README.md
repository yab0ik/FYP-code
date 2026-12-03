# FPGA-Based Hardware Acceleration of Options Pricing

A neural-network surrogate of Black-Scholes call pricing, to be quantised to fixed point and
run on a Digilent Nexys A7-100T. Black-Scholes is used as a controlled testbed because it has
an exact analytical oracle.

## Status

| Objective | Status |
|---|---|
| B1 analytical pricer | Done (`src/optfpga/pricing`) |
| B2 float surrogate | Done and frozen: `[64,64,64]` ReLU, seed 44, in `artifacts/b2_final` |
| S4a 2D / widened-domain ablation | Done: Decision Gate 0 failed, B3 keeps the frozen 4D model |
| B3 fixed-point golden model | Next (`src/optfpga/quant`, `src/optfpga/golden`) |
| B4-B6 RTL, board integration, benchmarking | Planned (`rtl/`, `tb/`, `vivado/`, `bench/`) |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pytest
```

## Layout

| Path | Contents | In git |
|---|---|---|
| `data/black_scholes_dataset.npz` | B2 dataset: 80k/10k/10k, seed 42 | Yes |
| `artifacts/b2_final/` | Frozen B2 model: weights, training-only normalisation, config, history | Yes |
| `artifacts/s4a_*` | S4a datasets, runs, summary, plots | Yes |
| `results/` | Raw sweep, stress and baseline runs | No (local only) |
| `bloomberg_data/` | Licensed Bloomberg OMON SPX exports | No (never push) |

## Reproducing results

```powershell
python src/optfpga/nn/train.py                       # train with configs/default.yaml
python src/optfpga/nn/evaluate.py artifacts/b2_final  # test-split metrics
python scripts/sweep_b2.py                           # B2 architecture sweep
python scripts/stress_test.py                        # 1M-sample stress test
python scripts/error_analysis.py                     # error plots into docs/figures
python scripts/run_s4a.py                            # S4a, see docs/s4a_experiments.md
```

`run_s4a.py` needs `bloomberg_data/spx_2078_benchmark.csv`, which is not in the repository.
