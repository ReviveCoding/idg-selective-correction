# IDG Selective Correction

When should a gradient-boosting model leave a prediction unchanged? Under squared error, a correction helps only when it points toward the target and moves less than twice the absolute residual. IDG uses this distinction to study how far to move a prediction.

On mixed-bias regression, the prespecified blend reduced MSE from 0.188188 to 0.186517 relative to direct residual correction (0.89%, Holm-adjusted p = 0.003418). An exploratory selector reached 0.180622, while spline ridge reached 0.081314. [Method comparison](TECHNICAL_REPORT.md)

## Reproduce the results

With Python 3.12, run these commands from the repository root in a fresh environment.

```sh
python -m pip install -r requirements.txt
python tools/check_results.py
```

This recomputes all seven paired comparisons from the checked-in tables. D1 and D2 pass the Holm correction. The other five comparisons remain unresolved. The [primary table](idg_v17_cloud/out/summary/primary.csv) lists every estimate, confidence interval, raw and adjusted p-value, win count and tie count.

| Study | Implementation | Results |
| --- | --- | --- |
| Directional residuals | [Training](idg_v16/src/direction_exp.py) · [Selection and blending](idg_v17_cloud/src/direction.py) | [MSE and MAE by bias profile](idg_v17_cloud/out/summary/direction_by_profile.csv) |
| Compute allocation | [Routing policies](idg_v17_cloud/src/routing.py) | [Error and head calls by budget](idg_v17_cloud/out/summary/routing_by_budget.csv) |
| KITTI car detection | [Box selection](idg_v17_cloud/src/vision.py) · [Early screen](idg_v17_cloud/src/early_pass.py) | [Detection metrics](idg_v17_cloud/out/vision/metrics.csv) |
| Engine life prediction | [C-MAPSS](idg_v17_cloud/src/engine.py) · [N-CMAPSS](idg_v17_cloud/src/nc.py) | [Endpoint scores](idg_v17_cloud/out/engine/metrics.csv) · [Flight scores](idg_v17_cloud/out/nc/metrics.csv) |

[Experiment settings](idg_v17_cloud/protocol.json) · [Statistical tests](idg_v17_cloud/src/primary.py) · [Verification script](idg_v17_cloud/src/verify.py) · [Reproduction guide](REPRODUCE.md)

## Fitted models

[Release v1.7.0](https://github.com/ReviveCoding/idg-selective-correction/releases/tag/v1.7.0) provides three model bundles and two sets of saved predictions. The repository contains the code, settings and tables. To run one fitted correction, save the [direction bundle](https://github.com/ReviveCoding/idg-selective-correction/releases/download/v1.7.0/IDG-v1.7.0-direction.zip) in `downloads/` and run the following command.

```sh
python tools/predict.py downloads/IDG-v1.7.0-direction.zip --seed 700
```

The example uses eight synthetic features. The script verifies the archive before loading the model. Only load trusted pickle files. See [data sources and terms](SOURCES.md) for the scope of the KITTI and NASA materials.

## Technical report

[PDF, 13 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
