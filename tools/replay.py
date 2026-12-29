"""Replay calibration and inference in a new directory using only the public evidence."""

import argparse
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import pandas as pd

from archives import sha, stage
from check_results import check_files, require


QUERY_SHA = "c302312f574f83338506446c8a3b0ed887fcbc24de62271e9091c82bc46e20ae"
REBUILT = {
    "engine": ("predictions.csv.gz", "metrics.csv", "blind_temporal.csv", "source_cv.csv", "selection.json"),
    "vision": ("metrics.csv", "per_drive.csv.gz", "selection.json"),
    "nc": ("dev_phase_cv.csv", "predictions.csv.gz", "per_engine.csv", "metrics.csv", "selection.json"),
    "diagnostics": ("early_pass_table.csv", "early_pass_frames.csv.gz", "early_pass_selection.json"),
    "summary": ("direction_by_profile.csv", "routing_by_budget.csv", "routing_by_environment.csv",
                "primary.csv", "verification.json"),
}


def content(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


def run(work, evidence, verify_only):
    project = stage(work, {"evidence": evidence}) / "idg_v17_cloud"
    out = project / "out"
    if verify_only:
        subprocess.run([sys.executable, "-B", str(project / "run_cloud.py"), "verify"],
                       check=True, cwd=work)
        return

    # These columns reconstruct the original query table without any predictions.
    columns = ["cohort", "unit", "age", "cut", "y"]
    q = pd.read_csv(out / "engine/predictions.csv.gz", usecols=columns, float_precision="round_trip")
    data = q[columns].to_csv(index=False, lineterminator=chr(10)).encode()
    require(sha(data) == QUERY_SHA, "Engine query table differs from the study")
    (out / "engine/queries.csv").write_bytes(data)

    # The public archive supplies the nine low-resolution features used by
    # the screen. Its saved predicted utilities are never passed to the fit.
    frames = out / "diagnostics/early_pass_frames.csv.gz"
    from importlib.util import module_from_spec, spec_from_file_location
    source = project / "src"
    sys.path.insert(0, str(source))
    spec = spec_from_file_location("screen", source / "early_pass.py")
    screen = module_from_spec(spec)
    spec.loader.exec_module(screen)
    cols = ["image", "drive", *screen.FEATURES]
    observed = pd.read_csv(frames, usecols=cols + ["cohort"], dtype={"image": str, "drive": str},
                           float_precision="round_trip")

    def from_features(cohort):
        rows = observed.loc[observed.cohort == cohort, cols]
        require(not rows.empty and rows.image.is_unique, "Missing or repeated frame")
        return rows.reset_index(drop=True)

    screen.frame_inputs = from_features
    expected = {out / folder / name: content(out / folder / name)
                for folder, names in REBUILT.items() for name in names}
    for path in expected:
        path.unlink()  # Only staged copies. Require each output to be written from scratch.
    for name in ("engine", "vision", "nc", "early_pass", "primary", "verify"):
        if name == "early_pass":
            screen.main()
        else:
            subprocess.run([sys.executable, "-B", str(source / (name + ".py"))], cwd=work, check=True)
    changes = [str(p.relative_to(out)) for p, v in expected.items() if content(p) != v]
    require(not changes, f"Outputs differ from the archive {changes}")
    print(f"All {len(expected)} rebuilt outputs match. Gzip headers excluded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    check_files()
    with tempfile.TemporaryDirectory(prefix="idg-") as tmp:
        run(Path(tmp) / "study", args.evidence, args.verify_only)


if __name__ == "__main__":
    main()
