"""Reconstruct fixed-geometry detections, measure exactly one additional candidate per frame."""
from pathlib import Path
import pickle
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "idg_v16/src"))
import vision_exp as old

OUT = ROOT / "out/vision"
FEATURES = ["native_score", "low_iou", "low_score", "low_joint", "anchor_iou", "width_fraction", "height_fraction"]

def extract(cohort, models):
    md, labels = old.meta(cohort)
    tab, extra, _, _ = old.prepare(md)
    anchors, geo, cand = old.candidates(tab)
    gain = np.column_stack([m.predict(geo) for m in models])
    boxes, _ = old.menu(anchors, cand, gain, np.arange(12), .2)
    fields = ["image", *old.v.BOX, "score", "drive"]
    baseline = tab[fields].copy()
    baseline.loc[:, old.v.BOX] = boxes
    additions = extra["HIGH20_S1"].copy().reset_index(drop=True)
    assert additions.image.is_unique
    coords = additions[old.v.BOX].to_numpy()
    groups = tab.groupby("image", sort=False).indices
    evidence = []
    for i, name in enumerate(additions.image):
        with np.load(old.ROOT / "input/proposals" / (name + ".npz")) as src:
            lo, hi = src["low"], src["high"]
            height, width = src["hw"]
        dist = np.max(np.abs(hi[:, :4] - coords[i]), axis=1)
        matches = np.flatnonzero(dist < 1e-8)
        assert len(matches), name
        native = float(hi[matches, 4].max())
        assert abs(min(.2499999, native) - additions.score.iloc[i]) < 1e-8
        oi = old.ious(coords[i], lo[:, :4]) if len(lo) else np.zeros(0)
        j = int(oi.argmax()) if len(oi) else 0
        aa = anchors[groups.get(name, [])]
        ai = old.ious(coords[i], aa).max(initial=0) if len(aa) else 0.
        evidence.append((native, oi[j] if len(oi) else 0., lo[j,4] if len(oi) else 0.,
                         (oi*lo[:,4]).max(initial=0), ai,
                         (coords[i,2]-coords[i,0])/width,(coords[i,3]-coords[i,1])/height))
    all_boxes = pd.concat([baseline, additions], ignore_index=True)
    facts = all_boxes[["image", "drive", "score"]].copy()
    facts["extra"] = np.arange(len(facts)) >= len(baseline)
    for j, feature in enumerate(FEATURES):
        facts[feature] = np.nan
        facts.loc[facts.extra, feature] = np.asarray(evidence)[:, j]
    for suffix, threshold in [("70",.7),("50",.5)]:
        assignment, gt, ign = old.v.match(all_boxes, labels, threshold=threshold, ignore=True)
        facts["tp"+suffix] = (assignment >= 0).astype(int)
        facts["small"+suffix] = ((assignment >= 0) & (gt[:,3]-gt[:,1] < 25)).astype(int)
        facts["ignore"+suffix] = ign.astype(int)
    den = pd.read_csv(old.OUT/cohort/"denominators.csv", dtype={"drive":str})
    counts = md.groupby("drive").size().rename("images")
    den = den.join(counts, on="drive")
    assert den.images.notna().all() and den.images.sum() == len(md)
    facts.to_csv(OUT / (cohort + "_observations.csv.gz"), index=False)
    den.to_csv(OUT / (cohort + "_denominators.csv"), index=False)
    ref = pd.read_csv(old.OUT/cohort/"metrics.csv")
    for name, mask in [("GEO12",~facts.extra),("G12_HIGH20_S1",np.ones(len(facts),bool))]:
        for suffix in ["70","50"]:
            order=facts[mask & (facts["ignore"+suffix]==0)].sort_values("score",ascending=False,kind="stable")
            tp=order["tp"+suffix].to_numpy()
            row=ref[(ref.arm==name)&np.isclose(ref.thr,int(suffix)/100)].iloc[0]
            ap=old.ap(tp,1-tp,int(den["gt"].sum()))
            assert (tp.sum(), len(tp)-tp.sum()) == (row.tp, row.fp)
            assert abs(ap-row.ap)<1e-11
    print(cohort, len(md), len(additions), "v1.6 baseline and recovery matched",flush=True)

if __name__ == "__main__":
    models=pickle.loads((old.OUT/"gain_models.pkl").read_bytes())
    for cohort in ["DEV15","OLD6","FRESH36"]:
        extract(cohort, models)
