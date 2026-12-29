"""Source-only selection of causal failure-cycle smoothing and sensor/clock weights."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"out/engine"
HALF_LIVES=(0,2,7,21)

def combine_hist(history, half_life, robust=False):
    if half_life==0: return history[:,-1].copy()
    z=history
    if robust:
        mid=np.nanmedian(z,axis=1)
        width=np.maximum(1.,1.4826*np.nanmedian(np.abs(z-mid[:,None]),axis=1))*3
        z=np.clip(z,(mid-width)[:,None],(mid+width)[:,None])
    w=2.**(-np.arange(z.shape[1]-1,-1,-1)/half_life)
    return np.nansum(z*w,axis=1)/(np.isfinite(z)@w)

def weight(b,c,y,prior=0.,energy=0.):
    d=c-b
    return float(np.clip((d@(y-b)+energy*prior)/max(d@d+energy,1e-12),0,1))

def main():
    q=pd.read_csv(OUT/"queries.csv");h=np.load(OUT/"histories.npz")
    a=q.age.to_numpy(); y=q.y.to_numpy()
    b={k:np.maximum(0,combine_hist(h["base"],k)-a) for k in HALF_LIVES}
    c={k:np.maximum(0,combine_hist(h["clock"],k)-a) for k in HALF_LIVES}
    source=q.cohort.eq("SOURCE").to_numpy()
    ordered=sorted(q.loc[source,"unit"].unique(),key=lambda u:hashlib.sha256(f"IDG17-engine-{u}".encode()).digest())
    fold={unit:i%4 for i,unit in enumerate(ordered)}
    foldid=q.unit.map(fold).fillna(-1).to_numpy()
    cv=[];fold_losses=[]
    for k in HALF_LIVES:
        mse=[]
        for i in range(4):
            train=source&(foldid!=i);valid=source&(foldid==i)
            alpha=weight(b[k][train],c[k][train],y[train])
            pred=b[k][valid]+alpha*(c[k][valid]-b[k][valid])
            errors=(y[valid]-pred)**2
            mse.extend(errors.tolist())
            fold_losses.append({"half_life":k,"fold":i,"n_rows":len(errors),"alpha":alpha,"mse":np.mean(errors)})
        cv.append(float(np.mean(mse)))
    best=HALF_LIVES[int(np.argmin(cv))]
    def fit(k):
        return weight(b[k][source],c[k][source],y[source])
    alpha=fit(best);current=fit(0)
    b1,c1=b[best],c[best];age_cut=float(np.median(a[source]))
    strength=.25*np.sum((c1[source]-b1[source])**2)/2
    age_weights=[]
    for g in [a<=age_cut,a>age_cut]:
        m=source&g
        age_weights.append(weight(b1[m],c1[m],y[m],alpha,strength))
    robust_b=np.maximum(0,combine_hist(h["base"],best,True)-a)
    robust_c=np.maximum(0,combine_hist(h["clock"],best,True)-a)
    robust_w=weight(robust_b[source],robust_c[source],y[source])
    life=float((OUT/"source_mean_life.txt").read_text())
    pred={"BASE":b[0],"CLOCK_PRIOR":c[0],"HALF_INSTANT":(b[0]+c[0])/2,
          "SOURCE_INSTANT":b[0]+current*(c[0]-b[0]),"BASE_EWMA":b1,"CLOCK_EWMA":c1,"HALF_EWMA":(b1+c1)/2,
          "SOURCE_EWMA":b1+alpha*(c1-b1),"AGE_EWMA":b1+np.where(a<=age_cut,*age_weights)*(c1-b1),
          "ROBUST_EWMA":robust_b+robust_w*(robust_c-robust_b),
          "CLOCK_MED15":np.maximum(0,np.nanmedian(h["clock"][:,-15:],axis=1)-a),
          "SOURCE_MEAN_LIFE":np.maximum(0,life-a),"COUNTDOWN_1000":np.maximum(0,1000-a)}
    frame=q.assign(**pred)
    frame.to_csv(OUT/"predictions.csv.gz",index=False)
    labeled=frame[frame.y.notna() & frame.cohort.ne("SOURCE")]
    rows=[]
    for (cohort,cut),v in labeled.groupby(["cohort","cut"]):
        for arm in pred:
            e=(v[arm]-v.y).to_numpy()
            rows.append((cohort,cut,arm,len(e),np.mean(e**2),np.sqrt(np.mean(e**2)),np.mean(np.abs(e)),np.mean(e)))
    pd.DataFrame(rows,columns=["cohort","cut","arm","n_engines","mse","rmse","mae","bias"]).to_csv(OUT/"metrics.csv",index=False)
    blind=frame[frame.cohort.isin(["PHM08_TEST","PHM08_FINAL"])]
    aln=pd.read_csv(OUT/"alignment_controls.csv.gz")
    wide=aln.pivot(index=["cohort","unit","cut"],columns="mode",values="p").reset_index()
    blind=blind.merge(wide,on=["cohort","unit","cut"],validate="one_to_one")
    rows=[]
    for cohort,v in blind.groupby("cohort"):
        for arm in [*pred,"RAW","BOTH"]:
            z=v.pivot(index="unit",columns="cut",values=[arm,"age"])
            gap=z["age"]["LATE"]-z["age"]["EARLY"]
            err=z[arm]["EARLY"]-z[arm]["LATE"]-gap
            rows.append((cohort,arm,len(z),np.sqrt(np.mean(err**2)),np.mean(err),np.mean(z[arm]["EARLY"]<gap)))
    pd.DataFrame(rows,columns=["cohort","arm","n_engines","elapsed_rmse","elapsed_bias","below_observed_horizon_rate"]).to_csv(OUT/"blind_temporal.csv",index=False)
    pd.DataFrame(fold_losses).to_csv(OUT/"source_cv.csv",index=False)
    info={"half_life":best,"cv_mean_mse":dict(zip(HALF_LIVES,cv)),"source_units":len(ordered),"source_observations":int(source.sum()),
          "source_only":True,"source_alpha":alpha,"instant_alpha":current,"age_cut":age_cut,
          "age_weights":age_weights,"robust_weight":robust_w}
    (OUT/"selection.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info))

if __name__=="__main__":main()
