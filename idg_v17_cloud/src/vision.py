"""Select an extra-box acceptance rule on tracking drives and score archived detections."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"out/vision"
FEATURES=["native_score","low_iou","low_score","low_joint","anchor_iou","width_fraction","height_fraction"]
COSTS=(.1,.25,.5,1.)

def read(cohort):
    data=pd.read_csv(OUT/(cohort+"_observations.csv.gz"),dtype={"drive":str,"image":str})
    den=pd.read_csv(OUT/(cohort+"_denominators.csv"),dtype={"drive":str})
    return data,den

def probabilities(train,test):
    tr=train[train.ignore70==0]
    if tr.tp70.nunique()<2:
        return np.full(len(test),(tr.tp70.sum()+1)/(len(tr)+2))
    estimator=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500,random_state=1704))
    estimator.fit(tr[FEATURES],tr.tp70)
    return estimator.predict_proba(test[FEATURES])[:,1]

def menus(extra,p):
    n=len(extra); full=np.ones(n,bool);none=np.zeros(n,bool)
    native=extra.native_score.to_numpy();overlap=extra.low_iou.to_numpy()
    low=extra.low_score.to_numpy()
    rules={"GEO12":(none,native),"INCUMBENT":(full,extra.score.to_numpy()),
           "NATIVE_RERANK":(full,native),"PROB_RERANK":(full,p)}
    for th in [.2,.4,.6]: rules[f"NATIVE_{int(100*th)}"]=(native>=th,native)
    for th in [.25,.50]: rules[f"AGREE_{int(100*th)}"]=((overlap>=th)&(low>=.05),native)
    for th in [.25,.4]:
        rules[f"JOINT_{int(100*th)}"]=((native>=th)&(overlap>=.25)&(low>=.05),native)
    for th in [.15,.25,.35,.50,.65]: rules[f"PROB_{int(100*th)}"]=(p>=th,p)
    return rules

def ap(scores,tp,total):
    order=np.argsort(-scores,kind="stable")
    hits=np.cumsum(tp[order]);prec=hits/np.arange(1,len(hits)+1)
    envelope=np.r_[np.maximum.accumulate(prec[::-1])[::-1],0.]
    return float(envelope[np.searchsorted(hits,np.linspace(0,1,101)*total-1e-12)].mean())

def evaluate(cohort,data,den,probs):
    base=data[~data.extra].copy();extra=data[data.extra].copy()
    total=int(den["gt"].sum());small_total=int(den.small_gt.sum());nimages=int(den.images.sum())
    rows=[]; drives=[]
    for arm,(keep,values) in menus(extra,probs).items():
        add=extra.loc[keep].copy()
        if arm!="INCUMBENT":add["score"]=.249999*(.02+.98*np.asarray(values)[keep])
        assert add.empty or add.score.max()<base.score.min()
        merged=pd.concat([base,add],ignore_index=True)
        for suf in ["70","50"]:
            piece=merged[merged["ignore"+suf]==0].copy()
            piece["tp"]=piece["tp"+suf];piece["fp"]=1-piece.tp;piece["small"]=piece["small"+suf]
            tp=int(piece.tp.sum());fp=int(piece.fp.sum());small=int(piece.small.sum())
            row={"cohort":cohort,"iou":int(suf)/100,"arm":arm,"images":nimages,"drives":len(den),
                 "high_passes":0 if arm=="GEO12" else int(.2*nimages),"extra_boxes":len(add),"gt":total,
                 "tp":tp,"fp":fp,"precision":tp/(tp+fp),"recall":tp/total,"small_gt":small_total,
                 "small_tp":small,"small_recall":small/small_total,"ap":ap(piece.score.to_numpy(),piece.tp.to_numpy(),total)}
            for cost in COSTS:row[f"utility_{cost:g}"]=(tp-cost*fp)/nimages
            rows.append(row)
            if suf=="70":
                counts=piece.groupby("drive")[["tp","fp","small"]].sum()
                for record in den.merge(counts,how="left",left_on="drive",right_index=True).fillna(0).to_dict("records"):
                    record.update({"cohort":cohort,"arm":arm});drives.append(record)
    return pd.DataFrame(rows),pd.DataFrame(drives)

def main():
    data,den=read("DEV15")
    extra=data[data.extra].reset_index(drop=True)
    oof=np.full(len(extra),np.nan)
    for drive in extra.drive.unique():
        ix=extra.drive==drive
        oof[ix]=probabilities(extra[~ix],extra[ix])
    assert np.isfinite(oof).all()
    dev,drive=evaluate("DEV15",data,den,oof)
    a=dev[dev.iou==.7].set_index("arm");b=a.loc["GEO12"];inc=a.loc["INCUMBENT"]
    pool=a.drop(index="GEO12").copy()
    pool=pool[(pool.tp-b.tp>=.7*(inc.tp-b.tp))&(pool.small_tp-b.small_tp>=.7*(inc.small_tp-b.small_tp))]
    chosen=pool.sort_values(["utility_0.25","fp"],ascending=[False,True],kind="stable").index[0]
    selection={"arm":chosen,"source":"DEV15 leave-one-drive-out probabilities","eligible":pool.index.tolist(),
               "n_development_drives":len(den),"n_extra_development":len(extra)}
    (OUT/"selection.json").write_text(json.dumps(selection,indent=2))
    all_rows=[dev];all_drives=[drive]
    for cohort in ["OLD6","FRESH36"]:
        td,dd=read(cohort)
        prob=probabilities(extra,td[td.extra])
        frame,drv=evaluate(cohort,td,dd,prob)
        all_rows.append(frame);all_drives.append(drv)
    table=pd.concat(all_rows,ignore_index=True);by=pd.concat(all_drives,ignore_index=True)
    table["selected"]=table.arm.eq(chosen)
    table.to_csv(OUT/"metrics.csv",index=False)
    by.to_csv(OUT/"per_drive.csv.gz",index=False)
    print("Selected from development:",chosen,"cohorts",table.cohort.nunique(),"rules",table.arm.nunique())

if __name__=="__main__":main()
