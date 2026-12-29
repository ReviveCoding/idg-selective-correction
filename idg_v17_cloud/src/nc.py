"""Development-only selection of global and age-specific shrinkage on N-CMAPSS."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/"out/nc"
QUANTILES=(.2,.4,.6,.8)
def fit(frame,q,penalty=.25):
    d=(frame.AUG-frame.OPS).to_numpy();err=(frame.y-frame.OPS).to_numpy()
    wt=(1/frame.groupby("unit").unit.transform("size")).to_numpy()
    ed=wt*d*d; ey=wt*d*err
    glob=float(np.clip(ey.sum()/max(1e-12,ed.sum()),0,1))
    phase=float(frame.cycle.quantile(q))
    reg=penalty*ed.sum()/frame.unit.nunique()
    alpha=[]
    for selected in [frame.cycle.to_numpy()<=phase,frame.cycle.to_numpy()>phase]:
        alpha.append(float(np.clip((ey[selected].sum()+reg*glob)/max(1e-12,ed[selected].sum()+reg),0,1)))
    return glob,phase,alpha

def predict(data,config):
    glob,phase,weights=config
    return data.OPS+np.where(data.cycle<=phase,*weights)*(data.AUG-data.OPS)

def main():
    source=ROOT.parent/"idg_v16_recovery/out/nc"
    if not source.exists():source=OUT/"source"
    dev=pd.read_csv(source/"dev_loo.csv.gz");test=pd.read_csv(source/"test_predictions.csv.gz")
    assert set(dev.unit).isdisjoint(test.unit)
    loo=[]
    for units in sorted(dev.unit.unique()):
        tr=dev[dev.unit!=units];va=dev[dev.unit==units]
        for q in QUANTILES:
            cf=fit(tr,q)
            loo.append((int(units),q,float(np.mean((predict(va,cf)-va.y)**2)),cf[1]))
    cv=pd.DataFrame(loo,columns=["held_unit","quantile","mse","threshold"]);cv.to_csv(OUT/"dev_phase_cv.csv",index=False)
    best=float(cv.groupby("quantile").mse.mean().idxmin())
    config=fit(dev,best);unreg=fit(dev,best,0.)
    pred=test[["unit","cycle","y","OPS","AUG","RAW","AGE","HALF","DEV_BLEND"]].copy()
    pred["PHASE_SHRUNK"]=predict(test,config)
    pred["PHASE_UNREG"]=predict(test,unreg)
    pred.to_csv(OUT/"predictions.csv.gz",index=False)
    rows=[]
    for u,d in pred.groupby("unit"):
        for arm in pred.columns[3:]:
            e=(d[arm]-d.y).to_numpy()
            rows.append((u,arm,len(d),np.mean(e**2),np.mean(np.abs(e))))
    by=pd.DataFrame(rows,columns=["unit","arm","n_cycles","mse","mae"]);by.to_csv(OUT/"per_engine.csv",index=False)
    summary=by.groupby("arm",as_index=False).agg(mse=("mse","mean"),mae=("mae","mean"),n_units=("unit","size"),n_cycles=("n_cycles","sum"))
    summary["rmse"]=np.sqrt(summary.mse);summary.to_csv(OUT/"metrics.csv",index=False)
    (OUT/"selection.json").write_text(json.dumps({"dev_units":6,"selected_quantile":best,"global_alpha":config[0],"threshold":config[1],"weights":config[2],
                                               "penalty_per_mean_engine_energy":.25, "unregularized_weights":unreg[2]},indent=2))

if __name__=="__main__":main()
