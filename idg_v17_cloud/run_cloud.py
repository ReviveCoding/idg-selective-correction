"""Replay the reported evidence or refit the v1.7 models from the included inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
REPLAY = ("engine", "vision", "nc", "early_pass", "primary", "verify")
REFIT = (
    "fit_new_direction", "direction", "engine_evidence", "engine", "vision_evidence",
    "vision", "routing", "nc", "early_pass", "engine_landmarks", "noise_floor",
    "runtime_followup", "primary", "verify",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "replay", "refit"))
    options = parser.parse_args()
    stages = {"verify": ("verify",), "replay": REPLAY, "refit": REFIT}[options.mode]
    local_modules = (
        PROJECT / "src", WORKSPACE / "idg_v15/src", WORKSPACE / "idg_v15/vendor/src",
        WORKSPACE / "idg_v16/src",
    )
    env = os.environ.copy()
    paths = [str(p) for p in local_modules]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["IDG17_REFIT"] = "1" if options.mode == "refit" else "0"
    for stage in stages:
        print(f"Running {stage}", flush=True)
        subprocess.run([sys.executable, str(PROJECT / "src" / f"{stage}.py")],
                       cwd=WORKSPACE, env=env, check=True)


if __name__ == "__main__":
    main()
