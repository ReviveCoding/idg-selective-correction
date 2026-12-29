from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from vision import ROOT,OUT,read,probabilities,menus,ap

T=ROOT/"out/diagnostics"
FEATURES=["max_weak","second_weak","weak_count","strong_count","all_count","mean_weak","weak_x","weak_y","relative_h"]
FRACTIONS=(.50,.75,.90,1.)
SRC=ROOT.parent/"idg_v16"

def frame_inputs(cohort):
    md=pd.read_csv(SRC/"out/vision"/cohort/"images.csv",dtype=str)
    data=[]
    for im in md.image:
        with np.load(SRC/"input/proposals"/(im+".npz")) as z:
            lo=z["low"]; height,width=z["hw"]
        weak=lo[((lo[:,3]-lo[:,1])<=32)&(lo[:,4]<.25)]
        if len(weak):
            idx=np.argsort(-weak[:,4],kind="stable");first=weak[idx[0]]
            second=weak[idx[1],4] if len(weak)>1 else 0.
            row=(first[4],second,np.log1p(len(weak)),np.log1p((lo[:,4]>=.25).sum()),np.log1p(len(lo)),
                 weak[:,4].mean(),(first[0]+first[2])/(2*width),(first[1]+first[3])/(2*height),(first[3]-first[1])/height)
        else:row=(0.,0.,0.,np.log1p((lo[:,4]>=.25).sum()),np.log1p(len(lo)),0.,0.,0.,0.)
        data.append(row)
    f=pd.concat([md,pd.DataFrame(data,columns=FEATURES)],axis=1)
    idx=np.argsort(-f.max_weak.to_numpy(),kind="stable")[:int(.2*len(f))]
    return f.iloc[idx].sort_index().reset_index(drop=True)

def prob_on_held(train, test):
    return pd.Series(probabilities(train,test),index=test.index)

def logo(extra):
    p=pd.Series(np.nan,index=extra.index)
    for d in extra.drive.unique():
        keep=extra.drive.eq(d)
        p.loc[keep]=prob_on_held(extra[~keep],extra[keep])
    return p

def frame_rewards(frames, extra, probs, policy):
    keep,_=menus(extra,np.asarray(probs))[policy]
    allowed=extra.loc[keep & extra.ignore70.eq(0)].copy()
    values=pd.Series(allowed.tp70.to_numpy()-.25*(1-allowed.tp70.to_numpy()),index=allowed.image)
    return frames.image.map(values).fillna(0).to_numpy()

def fit_value(frames,extra,policy):
    p=logo(extra)
    y=frame_rewards(frames,extra,p,policy)
    return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(frames[FEATURES],y)

def permutations(frames,scores):
    for name,values in [("UNCERT",frames.max_weak.to_numpy()),("RIDGE",np.asarray(scores))]:
        for f in FRACTIONS:
            ix=np.argsort(-values,kind="stable")[:int(f*len(frames))]
            yield f"{name}_{int(f*100)}",set(frames.image.iloc[ix])

def score(cohort,data,den,frames,early_scores,extra,post,policy):
    keep,vals=menus(extra,np.asarray(post))[policy]
    accepted=extra.loc[keep].copy()
    if policy!="INCUMBENT":accepted["score"]=.249999*(.02+.98*vals[keep])
    baseline=data[(~data.extra)&(data.ignore70==0)].copy()
    res=[]
    for name,images in permutations(frames,early_scores):
        ext=accepted[accepted.image.isin(images)]
        ok=ext[ext.ignore70==0]
        all_d=pd.concat([baseline,ok],ignore_index=True);tp=int(ok.tp70.sum());fp=len(ok)-tp
        res.append({"cohort":cohort,"screen":name,"n_images":int(den.images.sum()),"high_passes":len(images),
                   "extra_boxes":len(ext),"added_tp":tp,"added_fp":fp,"added_small_tp":int(ok.small70.sum()),
                   "added_utility":tp-.25*fp,"ap":ap(all_d.score.to_numpy(),all_d.tp70.to_numpy(),int(den["gt"].sum()))})
    return pd.DataFrame(res)

def main():
    policy=json.loads((OUT/"selection.json").read_text())["arm"]
    data,den=read("DEV15");extra=data[data.extra].reset_index(drop=True)
    frames=frame_inputs("DEV15")
    assert set(extra.image)<=set(frames.image)
    held_est=np.full(len(frames),np.nan);post=logo(extra)
    for d in frames.drive.unique():
        tr=frames.drive!=d
        model=fit_value(frames[tr],extra[extra.drive!=d],policy)
        held_est[~tr]=model.predict(frames.loc[~tr,FEATURES])
    assert np.isfinite(held_est).all()
    source=score("DEV15",data,den,frames,held_est,extra,post,policy)
    full=source[source.screen.eq("UNCERT_100")].iloc[0]
    feasible=source[(source.added_tp>=.85*full.added_tp)&(source.added_small_tp>=.80*full.added_small_tp)&(source.added_utility>=.85*full.added_utility)]
    chosen=feasible.sort_values(["high_passes","added_utility"],ascending=[True,False],kind="stable").iloc[0].screen
    final=fit_value(frames,extra,policy)
    all_rows=[source]
    all_inputs=[frames.assign(cohort="DEV15",predicted_utility=held_est)]
    for cohort in ["OLD6","FRESH36"]:
        ds,dd=read(cohort); ex=ds[ds.extra].reset_index(drop=True); framed=frame_inputs(cohort)
        assert set(ex.image)<=set(framed.image)
        scores=final.predict(framed[FEATURES]);p=probabilities(extra,ex)
        all_inputs.append(framed.assign(cohort=cohort,predicted_utility=scores))
        all_rows.append(score(cohort,ds,dd,framed,scores,ex,p,policy))
    r=pd.concat(all_rows,ignore_index=True);r["source_chosen"]=r.screen==chosen
    r.to_csv(T/"early_pass_table.csv",index=False)
    pd.concat(all_inputs,ignore_index=True).to_csv(T/"early_pass_frames.csv.gz",index=False)
    (T/"early_pass_selection.json").write_text(json.dumps({"post_filter":policy,"selected":chosen,"development_feasible":feasible.screen.to_list()},indent=2))
    print(r[r.source_chosen].to_string(index=False))
if __name__=="__main__":main()
