# Reproducing IDG v1.7

Choose a check by the question it answers. Run commands from the repository root with assertions enabled.

| Question | Required release files | Command |
| --- | --- | --- |
| Do the reported statistics follow from the tables? | None | `python tools/check_results.py` |
| Do the saved predictions support the comparisons? | Evidence | `python tools/replay.py downloads/IDG-v1.7.0-evidence.zip --verify-only` |
| Can the calibration stages and tables be rebuilt? | Evidence | `python tools/replay.py downloads/IDG-v1.7.0-evidence.zip` |
| Can the fitted blend score a new example? | Direction | `python tools/predict.py downloads/IDG-v1.7.0-direction.zip` |
| Do the released fits reproduce their saved scores? | Direction and evidence | `python tools/predict.py downloads/IDG-v1.7.0-direction.zip --check downloads/IDG-v1.7.0-evidence.zip` |
| Can all the saved objects be loaded? | Direction, routing and transfer | `python tools/check_models.py downloads` |

## Environment

The study used Python 3.12.14 on CPU. Use Python 3.12 in a clean environment with the numerical libraries pinned below. On Windows activate the environment with `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python tools/check_results.py
```

The table check needs only NumPy and pandas. None of the commands in the table require PyTorch. Keep line endings unchanged for checksum verification. On Linux run `sha256sum -c --quiet MANIFEST.sha256` before generating new outputs.

## Release files

Save the required ZIPs from [v1.7.0](https://github.com/ReviveCoding/idg-selective-correction/releases/tag/v1.7.0) in `downloads/`. Each archive includes a notice and an internal SHA-256 list. [assets.json](assets.json) pins the sizes, member counts and SHA-256 digests of the complete ZIPs. Python's zipfile module supports the LZMA compression used for the fitted objects.

| Filename | Contents |
| --- | --- |
| [IDG-v1.7.0-direction.zip](https://github.com/ReviveCoding/idg-selective-correction/releases/download/v1.7.0/IDG-v1.7.0-direction.zip) | 32 fitted snapshots and 32 calibration records. Each fit includes the GBRT, target scaling, seven neural variants, fit steps, two decision gates and the selected single expert. |
| [IDG-v1.7.0-routing.zip](https://github.com/ReviveCoding/idg-selective-correction/releases/download/v1.7.0/IDG-v1.7.0-routing.zip) | 16 base fits, 64 neural prefixes, 64 auxiliary bundles, 64 learned policies, 64 routing configurations and 16 scale records. |
| [IDG-v1.7.0-transfer.zip](https://github.com/ReviveCoding/idg-selective-correction/releases/download/v1.7.0/IDG-v1.7.0-transfer.zip) | Three KITTI box adjustment and selection bundles, two FD002 engine bundles and three calibration records. The vision components consume detector outputs. |
| [IDG-v1.7.0-evidence.zip](https://github.com/ReviveCoding/idg-selective-correction/releases/download/v1.7.0/IDG-v1.7.0-evidence.zip) | 62 files with paired synthetic scores, engine histories and predictions, detection evidence and frame features. No pickle files. |
| [IDG-v1.7.0-reference.zip](https://github.com/ReviveCoding/idg-selective-correction/releases/download/v1.7.0/IDG-v1.7.0-reference.zip) | 32 sets of synthetic predictions for the historical parity check in the original direction evaluator. |

Treat the 309 pickle files as executable content. Use only a trusted checkout and matching release. [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html) explains the security and version requirements. The public tools verify each selected ZIP and every member before deserialization. To verify all five archives without opening any model, run the following command. Omit any group you did not download.

```sh
python tools/archives.py downloads direction routing transfer evidence reference
```

## What each check measures

### Statistical reconstruction

[The primary design](idg_v17_cloud/protocol.json) was fixed internally before v1.7 scoring. It records the earlier cohorts, seven comparisons and the family-wise error procedure. The [diagnostic plan](idg_v17_cloud/diagnostics_protocol.json) and [early screen plan](idg_v17_cloud/early_pass_protocol.json) cover separate follow-ups.

| IDs | Paired observations | Inputs to the check |
| --- | --- | --- |
| D1–D3 | 16 newly fitted seeds, 700–715 | MIX rows in [direction](idg_v17_cloud/out/direction). Seeds 600–615 serve as historical checks. |
| V1 | 36 physical drives, 2,268 images | [Drive counts](results/fresh36_counts.csv) for both policies at IoU 0.70. Utility is (TP − 0.25 FP) per image. |
| R1–R2 | 248 FD004 engines | [Squared errors](results/fd004_squared_errors.csv) at the official cutoff. |
| S1 | 16 frozen seeds, 300–315 | [Routing](idg_v17_cloud/out/routing) at a 20% budget, equal weight across four IID environments per seed. |

The script calls the original paired test on these inputs. It draws 5,000 paired bootstrap samples for pointwise 95% intervals and uses two-sided sign flips. The 16-seed tests enumerate 65,536 assignments. Drive and engine tests sample 32,767 assignments each. The script recomputes Holm adjustments across all seven tests and checks every effect and decision against [primary.csv](idg_v17_cloud/out/summary/primary.csv). Only D1 and D2 passed at 0.05.

### Evidence replay

The original [verification script](idg_v17_cloud/src/verify.py) checks prediction-level effects, sample counts, timing parity, the previous primary table and the three design seals. The public replay runs in a temporary copy. It reconstructs the original engine query table from the cohort, unit, age, cutoff and outcome fields and verifies its checksum. For the early screen it reads only identifiers and nine observed low-resolution features from the saved frame table.

The replay removes 21 output files from that copy, refits the engine smoothing, KITTI filter, early screen and N-CMAPSS phase rules, then regenerates the primary statistics. It compares all 21 outputs byte for byte after decompressing gzip streams. The saved synthetic fits, detection observations and per-flight predictions stay fixed. Timings describe the archived machine.

### Fitted inference

```sh
python tools/predict.py downloads/IDG-v1.7.0-direction.zip --seed 700 --features 0.4 -0.3 0.6 -0.1 0.2 -0.2 0.4 0.1
```

The example takes the eight synthetic covariates in generator order. It prints standardized scores and converts the final blend back to target units. Without an injected shift the initial prediction is the fitted GBRT output. The parity check regenerates MIX inputs and their shifts without reading targets. It compares five scores per input against the archived prospective predictions, using the original absolute tolerance of 0.000002. It covers 4,096 examples for each of 32 fits.

The separate model check loads all 309 files, inspects their structure and exercises representative regressors with finite inputs. A file can hold multiple estimators or a policy. These snapshots support inference. They do not contain training optimizer states. The conventional comparators, gain switch and downstream filters are fit by the study scripts.

## Running the original stages

To preserve the archived tables, stage a fresh directory with all five bundles. The destination must be new. Install CPU PyTorch 2.10.0 for these stages using the original [environment](idg_v17_cloud/requirements.txt).

```sh
python -m pip install -r idg_v17_cloud/requirements.txt
python tools/archives.py downloads direction routing transfer evidence reference --stage runs/study
cd runs/study
export PYTHONPATH="$PWD/idg_v15/src:$PWD/idg_v15/vendor/src:$PWD/idg_v16/src:$PWD/idg_v17_cloud/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export IDG17_REFIT=1
python idg_v17_cloud/src/direction.py
python idg_v17_cloud/src/routing.py
```

These POSIX commands rescore the synthetic studies and refit their calibration stages even if prediction files already exist. To train the 16 new direction fits from scratch, run `python idg_v17_cloud/src/fit_new_direction.py` before scoring. The original defaults are three training workers and two workers for each scoring stage. Set `IDG17_WORKERS`, `IDG17_EVAL_WORKERS` and `IDG17_ROUTING_WORKERS` to change those counts.

For an end-to-end rerun with the original study inputs, start with a fresh staged copy. Restore the files in [external_inputs.sha256](results/external_inputs.sha256) from an authorized source and verify the list from the staged root. Then run `python idg_v17_cloud/run_cloud.py refit`. This requires the exact archived proposal caches and selected sensor samples as well as the source datasets. The stock launcher also expects those caches for its early-screen replay. Use the public replay above when working with the release alone. See [Sources](SOURCES.md) for the boundary between the original study and the public files.
