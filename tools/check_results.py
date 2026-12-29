"""Recompute all prespecified tests from per-seed, per-drive and per-engine scores."""

import csv
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

from archives import ROOT, sha


PROJECT = ROOT / "idg_v17_cloud"
OUT = PROJECT / "out"
sys.path.insert(0, str(PROJECT / "src"))
import primary


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_files():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with (ROOT / "results/provenance.csv").open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["status"] == "original":
                require(sha((ROOT / row["path"]).read_bytes()) == row["original_sha256"], row["path"])
    for key in ("protocol", "diagnostics_protocol", "early_pass_protocol"):
        expected = (PROJECT / (key + ".sha256")).read_text().split()[0]
        require(sha((PROJECT / (key + ".json")).read_bytes()) == expected, key)
    config = json.loads((PROJECT / "protocol.json").read_bytes())
    previous = ROOT / "idg_v16_recovery/reference/primary.csv"
    require(sha(previous.read_bytes()) == config["baseline_sha256"], "v1.6 table changed")
    receipt = json.loads((OUT / "summary/verification.json").read_bytes())
    require(sha((OUT / "summary/primary.csv").read_bytes()) == receipt["primary_csv_sha256"],
            "Primary table changed")
    return tuple(config["primary_family"])


def inputs():
    def concat(task):
        parts = sorted((OUT / task).glob("metrics_*.csv"))
        return pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)

    d = concat("direction")
    r = concat("routing")
    require(len(d) == 2688 and len(r) == 12800, "Unexpected score row count")
    require(not d.duplicated(["seed", "profile", "arm"]).any(), "Duplicate direction cell")
    require(not r.duplicated(["seed", "env", "scenario", "budget", "arm"]).any(),
            "Duplicate routing cell")
    m = d[(d.seed_group == "new") & (d.profile == "MIX")]
    m = m.pivot(index="seed", columns="arm", values="mse")
    require(list(m.index) == list(range(700, 716)), "Unexpected MIX seeds")
    require(r[r.budget == 0].groupby(["seed", "env", "scenario"]).mse.nunique().eq(1).all(),
            "Routing changes a zero-budget prediction")
    q = r[(r.scenario == "IID") & (r.budget == .2)]
    require(q.groupby(["seed", "arm"]).env.nunique().eq(4).all(), "Missing environment")
    route = q.groupby(["seed", "arm"]).mse.mean().unstack()
    require(list(route.index) == list(range(300, 316)), "Unexpected routing seeds")
    eng = pd.read_csv(ROOT / "results/fd004_squared_errors.csv", float_precision="round_trip")
    require(eng.unit.nunique() == len(eng) == 248, "Unexpected FD004 engine count")
    vis = pd.read_csv(ROOT / "results/fresh36_counts.csv")
    require(vis.groupby("drive").images.nunique().eq(1).all(), "Drive size mismatch")
    vis["utility"] = vis.tp - .25 * vis.fp
    kit = vis.pivot(index="drive", columns="arm", values="utility")
    kit["images"] = vis.groupby("drive").images.first()
    require(len(kit) == 36 and kit.images.sum() == 2268, "Unexpected KITTI sample")
    return {"D": m, "V": kit, "R": eng, "S": route}


def calculate(source):
    specs = (
        ("D1", "CONVEX_THREE", "DIRECT_ONE"), ("D2", "CONVEX_THREE", "CONVEX_TWO"),
        ("D3", "STRONG_PLUS_THREE", "CONVENTIONAL_VALID"),
        ("V1", "PROB_25", "INCUMBENT"), ("R1", "SOURCE_EWMA", "BASE"),
        ("R2", "SOURCE_EWMA", "CLOCK_PRIOR"), ("S1", "SHRINK_DISAGREE", "VALID_SINGLE"),
    )
    units = {"D": "independent model seed", "V": "physical drive", "R": "engine",
             "S": "frozen prefix seed"}
    outcomes = []
    for name, method, reference in specs:
        kind = name[0]
        outcomes.append(primary.test(name, "", "", method, reference, source[kind],
                                     units[kind], lower=kind != "V",
                                     den="images" if kind == "V" else None))
    table = pd.DataFrame(outcomes).set_index("id")
    previous = 0.
    for rank, (name, p) in enumerate(table.p_raw.sort_values().items()):
        previous = min(1., max(previous, p * (len(table) - rank)))
        table.loc[name, "p_holm"] = previous
    table["result"] = np.where(table.p_holm >= .05, "unresolved",
                               np.where(table.gain > 0, "improves", "worsens"))
    return table.drop(columns=["setting", "metric"])


def main():
    expected = check_files()
    recalculated = calculate(inputs())
    ref = pd.read_csv(OUT / "summary/primary.csv").set_index("id")
    require(tuple(ref.index) == tuple(recalculated.index) == expected, "Unexpected test family")
    pd.testing.assert_frame_equal(recalculated, ref[recalculated.columns],
                                  check_exact=False, rtol=1e-11, atol=1e-13)
    print(recalculated[["gain", "p_raw", "p_holm", "result"]].to_string())
    print("Verified all seven effects, intervals, sign tests and Holm decisions.")


if __name__ == "__main__":
    main()
