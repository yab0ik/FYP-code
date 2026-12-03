# S4a experiment comparison

All synthetic errors are on the common C/K scale. Newly trained models are means across seeds 42, 43, and 44; the frozen 4D baseline is seed 44. Bloomberg in-range results use each training domain's configured bounds. Expiry rows include all quotes at the nearest integer 16/29-day maturity, including out-of-domain quotes. Decision Gate 0 requires a 2D model to be within 1.25x the corresponding 4D domain reference validation MSE and use at most 2,128 MACs.

| Model | Domain | Params | MACs | Final val MSE | Gate 0 | Test C/K MAE/RMSE/p99.9/max | 1M stress C/K MAE/RMSE/p99.9/max | SPX in-range mid-MAE/pass | 16d mid-MAE/pass | 29d mid-MAE/pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64-64-64 4D baseline | original | 8705 | 8512 | 1.0596428e-07 | FAIL (1.000x) | 0.000244468/0.000322566/0.00121727/0.0027488 | 0.000245036/0.000323925/0.00133558/0.00422716 | 4.1115/27.085% | 3.5883/4.000% | 3.5058/25.333% |
| 64-64-64 4D widened | widened | 8705 | 8512 | 1.9906614e-07 | FAIL (1.000x) | 0.000333346/0.000442427/0.00197229/0.00403478 | 0.000333979/0.000444857/0.00209579/0.00795066 | 4.3383/16.505% | 3.8605/4.111% | 3.0996/19.222% |
| 16-16 2D original | original | 337 | 304 | 2.0275993e-06 | FAIL (19.135x) | 0.00103474/0.00140492/0.00692143/0.0133107 | 0.00103572/0.00142644/0.00714353/0.0553715 | 6.3236/14.071% | 7.9039/2.000% | 6.1177/15.222% |
| 32-32 2D original | original | 1185 | 1120 | 6.0009427e-07 | FAIL (5.663x) | 0.000546999/0.000762771/0.00410366/0.00715247 | 0.000541343/0.000778968/0.00416517/0.0452838 | 4.8141/15.892% | 3.2473/9.333% | 2.4156/29.222% |
| 16-16 2D widened | widened | 337 | 304 | 3.1211012e-06 | FAIL (15.679x) | 0.00130473/0.00177907/0.00898522/0.0283982 | 0.00129519/0.00177667/0.00882234/0.0685013 | 7.8409/10.009% | 8.88/4.778% | 6.9972/11.556% |
| 32-32 2D widened | widened | 1185 | 1120 | 6.840143e-07 | FAIL (3.436x) | 0.000588254/0.000823751/0.0049075/0.00889814 | 0.000591564/0.000843547/0.00476673/0.0435813 | 4.8412/16.829% | 4.506/10.222% | 3.8503/25.222% |

## Widened 4D regime breakdown

| Evaluation set | T regime | Count | C/K MAE | C/K RMSE | C/K p99.9 | C/K max |
|---|---|---:|---:|---:|---:|---:|
| test | T < 0.1 | 419 | 0.000473899 | 0.000689077 | 0.0037226 | 0.00403478 |
| test | T >= 0.1 | 9581 | 0.0003272 | 0.000428353 | 0.00171871 | 0.00256785 |
| stress | T < 0.1 | 40367 | 0.000469502 | 0.000700792 | 0.00450125 | 0.00795066 |
| stress | T >= 0.1 | 959633 | 0.000328279 | 0.000430742 | 0.00180303 | 0.00580855 |

## Reproducibility

- Widened dataset: 80,000/10,000/10,000 samples; split RNG streams spawned from seed 44; bounds in `C:\Users\BewTr\OneDrive\Desktop\FYP code\fyp-options-fpga\artifacts\s4a_widened_4d\dataset.npz` metadata.
- Training seeds: 42, 43, 44; Adam, cosine annealing over 300 epochs, batch size 256, learning rate 0.001.
- Stress seed: 20261203 (original domain) and 20261204 (widened), 1,000,000 samples each.
- Source quote rows: 2078; source CSV: `C:\Users\BewTr\Downloads\spx_2078_benchmark.csv`.
