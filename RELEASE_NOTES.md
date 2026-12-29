# Release notes

## v1.7.0 · 29 December 2026

The [study code](idg_v17_cloud/src), [experimental design](idg_v17_cloud/protocol.json) and [result tables](idg_v17_cloud/out) accompany the original technical report. The seven prespecified tests can be recalculated from a checkout. The [release](https://github.com/ReviveCoding/idg-selective-correction/releases/tag/v1.7.0) provides model snapshots and evidence separately.

The public replay matched 21 archived outputs after removing gzip headers. The NumPy inference check compared five scores for each of 131,072 synthetic inputs across 32 fitted seeds. The maximum absolute difference was 2.39 × 10⁻⁷ or less. These checks used the saved fits and observations. See [Reproduction](REPRODUCE.md) for the checks and [Sources](SOURCES.md) for the original inputs.

## Technical report · 25 December 2026

Selective directional correction for gradient boosting

The report derives the optimal scalar shrinkage rule and checks the published regression, detection and prognostics comparisons against the audited IDG report. The original run archives are separate.

The expanded edition includes “Estimating the correction without using the outcome twice” and the supporting calculations (13 pages).

[PDF](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)

Build the PDF from the repository root with two runs of `pdflatex TECHNICAL_REPORT.tex`.
