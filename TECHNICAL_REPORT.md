# Selective directional correction for gradient boosting

Technical report · idg-selective-correction

A residual model can predict the right direction and still make an estimate worse. The IDG studies examine how much to move a prediction, when to retain its original value and how the comparator changes the conclusion. This account follows the audited English research report of 20 November 2026. The [reproduction guide](REPRODUCE.md) maps the implementation and saved evidence to each comparison.

## Why direction alone is insufficient

Let $v$ be a base prediction, $y$ the target and $d$ a proposed change. Expanding the two squared errors gives

$$
(y-v)^2-(y-v-d)^2=2d(y-v)-d^2.
$$

A nonzero move improves realized error exactly when it has the residual's sign and magnitude below twice the absolute residual. For a fixed information set, the same calculation replaces the unknown residual by its conditional mean when comparing expected losses. A sign probability alone omits the size of mistakes. The early signed and directional stages also had unequal movement ranges, which motivates matching the available range in comparisons.

## Mixed-bias regression

| Method | MSE | Role |
| --- | ---: | --- |
| DIRECT_ONE | 0.188188 | Direct residual reference |
| CONVEX_THREE | 0.186517 | Prespecified blend |
| GAIN_SWITCH | 0.180622 | Exploratory selector |
| SPLINE_RIDGE | 0.081314 | Smooth-function comparator |

The blend reduced MSE by 0.89% relative to the direct residual (Holm-adjusted $p=0.003418$). The exploratory selector reduced it by 4.02% across 16 new training seeds. The much smaller spline error limits the conclusion to the stated residual comparison. The adjusted significance result belongs to the blend.

## Consequences for detection and prognostics

On 2,268 KITTI images from 36 drives, both detection policies spent 453 high-resolution passes. Filtering removed 84 of 195 added false positives and kept 43 of 49 added true positives. The 43.08% reduction concerns incremental false positives. Total false positives fell 2.06%, with AP101 unchanged at 0.491644 for IoU 0.70.

In N-CMAPSS DS08c, engine-balanced RMSE was 4.461 for age-phase weighting versus 4.710 for the operating-condition model, 4.609 for its global blend and 4.460 for an unregularized phase blend. Three of four engines improved against the operating-condition reference. The comparison gives little basis for ranking the two phase blends.

## Audit basis

Jinwoo Bae, “Directional residual correction for gradient boosting,” IDG audited English edition, 20 November 2026, sections 1–3 and 9–12. The report separates prespecified contrasts from post-selection diagnostics. The [design file](idg_v17_cloud/protocol.json) records the comparisons, seeds and evaluation units. The [primary table](idg_v17_cloud/out/summary/primary.csv) and [diagnostic tables](idg_v17_cloud/out/diagnostics) report them separately.

## Source record

- [Project documentation at 4ae9ee94d](https://github.com/ReviveCoding/idg-selective-correction/blob/4ae9ee94d21a9df9afa6666e6f208d25fdbae436/README.md)
