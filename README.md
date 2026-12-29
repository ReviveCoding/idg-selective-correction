# IDG Selective Correction

When should a gradient-boosting model leave a prediction unchanged? Under squared error, a correction helps only when it points toward the target and moves less than twice the absolute residual. IDG uses this distinction to study how far to move a prediction.

On mixed-bias regression, the prespecified blend reduced MSE from 0.188188 to 0.186517 relative to direct residual correction (0.89%, Holm-adjusted p = 0.003418). An exploratory selector reached 0.180622, while spline ridge reached 0.081314. [Method comparison](TECHNICAL_REPORT.md)

The technical report draws on the audited study record. The implementation and original experiment archives are maintained separately.

## Technical report

[PDF, 13 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
