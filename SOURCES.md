# Data sources and provenance

Jinwoo Bae's IDG v1.7 study package is the source of the experiment code, settings, saved estimates and fitted objects. The original archive was named `IDG_v17_Cloud_Reproducibility.zip`. Its SHA-256 digest is `e3852c819c4cc261f91917e968e619eb3360c9e90695ff76f39697964cfea0af`. All 3,410 listed members were checked against its internal manifest.

## What the repository preserves

[provenance.csv](results/provenance.csv) maps 212 source-package files to their original digests. All 39 Python modules are present. Thirty-seven are byte-identical. Two earlier reporting helpers, `report_tables.py` and `finalize_report.py`, use English display labels and an English report filename. Model fitting, inference and statistical code are unchanged. The 99 CSV files in that index include the reported tables, historical references, per-seed measurements and sample identifiers. The English technical report and its LaTeX source retain their previous contents.

The [v1.7 scripts](idg_v17_cloud/src) call earlier [v1.6 modules](idg_v16/src), [routing policies](idg_v15/src) and [supporting IDG code](idg_v15/vendor/src). These directories preserve the dependencies shipped with v1.7. Earlier stand-alone study distributions can require additional inputs and report templates.

The public utilities in [tools](tools) were added for this release. Two compact tables expose the paired units without requiring model files. [FD004](results/fd004_squared_errors.csv) squares each model's error on the official cutoff. [FRESH36](results/fresh36_counts.csv) retains frame counts, true positives and false positives per drive and policy. The original per-unit predictions and counts are in the evidence bundle. The [external input list](results/external_inputs.sha256) records 2,792 excluded files by relative path and digest for researchers with the study inputs.

## Synthetic regression and routing

[direction_exp.py](idg_v16/src/direction_exp.py) draws eight independent uniform features on [−1, 1]. The signal uses one-based indices,

$$
f(x) = 2x_1 + \sin(\pi x_2) + 0.5x_3^2 + 0.5x_4x_5.
$$

Training adds Gaussian noise with standard deviation 0.4. The MIX evaluation independently assigns zero, positive or negative spatial shifts, or positive or negative constant shifts to the base prediction. [direction.py](idg_v17_cloud/src/direction.py) separates calibration, model choice, blending and prospective evaluation. The [routing generator](idg_v17_cloud/src/routing.py) uses the same signal with four noise and bias environments, five evaluation scenarios and five budget levels. No external dataset is required to generate these synthetic examples.

## KITTI

Andreas Geiger, Philip Lenz, Christoph Stiller and Raquel Urtasun, [The KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/). See also Geiger, Lenz and Urtasun, “Are we ready for Autonomous Driving? The KITTI Vision Benchmark Suite,” CVPR 2012.

The study used the object and tracking benchmarks. It converted detector proposals into geometry features, cross-resolution agreement scores, selection rules and grouped detection counts. The release contains the resulting research tables, identifiers, fitted postprocessors and derived observations. KITTI-derived materials are subject to [Creative Commons Attribution-NonCommercial-ShareAlike 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Preserve attribution and use the same terms for adaptations of those materials.

The archived [detector manifest](idg_v15/input/detector_manifest.json) records the upstream weight hash and software versions. The study used [Ultralytics YOLOv8n](https://docs.ultralytics.com/models/yolov8/) trained on COCO. Obtain detector weights separately under the provider's terms. This release omits original images, source label archives, raw proposal caches and upstream detector weights.

## Aircraft engine data

- [C-MAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). A. Saxena and K. Goebel, Turbofan Engine Degradation Simulation Data Set, NASA Ames Prognostics Data Repository, 2008. The [file hashes](idg_v15/input/cmapss_meta.json) identify FD001–FD004. The transfer models were fitted on FD002. R1 and R2 evaluate FD004.
- [PHM 2008 Challenge](https://data.nasa.gov/dataset/phm-2008-challenge). The historical and censored endpoint analyses use the challenge engine series. The [NASA PCoE repository](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/) lists the original sources.
- [N-CMAPSS](https://ntrs.nasa.gov/citations/20205001125). M. Arias Chao, C. Kulkarni, K. Goebel and O. Fink, “Aircraft Engine Run-to-Failure Dataset under Real Flight Conditions,” Data, 2021. The source is [DS08c-008](idg_v16_recovery/input/nc_source.json). See [sampling metadata](idg_v16_recovery/out/nc/sampling.json) for the six development and four test engines.

Engine materials include fitted estimators, calibration settings, model scores, evaluation outcomes and derived histories. Raw trajectories, challenge archives, sampled sensor arrays and HDF5 files remain with their respective providers or the original study archive. Check the provider's current terms before acquiring or redistributing those inputs. No rights to third-party datasets, software or detector weights are granted by this repository.
