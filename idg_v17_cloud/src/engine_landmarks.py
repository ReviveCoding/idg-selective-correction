"""Compare censoring designs using source-only minimax regret and absolute-cycle risk sets."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from engine import combine_hist,HALF_LIVES
from engine_evidence import old,collect

ROOT=Path(__file__).resolve().parents[1]; O=ROOT/"out"; T=O/"diagnostics"
LANDMARKS=(50,75,100,125,150,175,200,225)
WEIGHTS=(0.,.25,.5,.75,1.)

def queries(domain,a):
    rows=[]
    for unit in np.unique(a[:,0]):
        seq=a[a[:,0]==unit]
        last=int(seq[-1,1])
        for age in LANDMARKS:
            if age <= last:rows.append((int(unit),age,"administrative",last-age,np.nan,np.nan))
        if domain=="SOURCE":
            _,ix,yy=old.points(seq,"SRC","FD002")
            rows.append((int(unit),int(seq[ix[0],1]),"single_hash",float(yy[0]),np.nan,np.nan))
    return pd.DataFrame(rows,columns=["unit","age","cut","y","base_ref","clock_ref"]).sort_values(["unit","age","cut"]).reset_index(drop=True)

def main():
    a=old.raw("FD002","train");a=a[np.isin(a[:,0],old.model["valid_units"])]
    with ZipFile(old.V15/"input/phm08.zip") as z:phm=np.loadtxt(z.open("train.txt"))
    datasets={"SOURCE":a,"FD004_COMPLETE":old.raw("FD004","train"),"PHM08":phm}
    info=[];bb=[];cc=[]
    for domain,mat in datasets.items():
        rows,b,c=collect(domain,mat,None,queries(domain,mat))
        info.extend(rows);bb.extend(b);cc.extend(c)
    q=pd.DataFrame(info,columns=["cohort","unit","age","cut","y"])
    original=pd.read_csv(O/"engine/queries.csv");oh=np.load(O/"engine/histories.npz")
    take=((original.cohort=="SOURCE")|((original.cohort=="FD004")&(original.cut=="OFFICIAL"))).to_numpy()
    add=original.loc[take].copy()
    add["cut"]=np.where(add.cohort=="SOURCE","four_fractions","official")
    frame=pd.concat([q,add],ignore_index=True)
    b0=np.concatenate([np.stack(bb),oh["base"][take]]);c0=np.concatenate([np.stack(cc),oh["clock"][take]])
    assert len(b0)==len(frame)
    base={h:np.maximum(0,combine_hist(b0,h)-frame.age.to_numpy()) for h in HALF_LIVES}
    clock={h:np.maximum(0,combine_hist(c0,h)-frame.age.to_numpy()) for h in HALF_LIVES}
    arms=[(h,w) for h in HALF_LIVES for w in WEIGHTS]
    def armname(h,w):return f"h{h}_w{int(100*w):02d}"
    for h,w in arms:frame[armname(h,w)]=base[h]+w*(clock[h]-base[h])
    names=[armname(h,w) for h,w in arms]
    scores=frame[["cohort","cut","unit"]].join(frame[names].sub(frame.y,axis=0)**2)
    by_unit=scores.groupby(["cohort","cut","unit"]).mean()
    stats=by_unit.groupby(["cohort","cut"]).mean()
    ref=stats.loc["SOURCE"].copy()
    regret=ref.div(ref.min(axis=1),axis=0)-1
    ranking=sorted(arms,key=lambda hw:(hw[0],abs(hw[1]-.5),hw[1]))
    tie=[armname(*s) for s in ranking]
    selected={design:ref.loc[design,tie].idxmin() for design in ref.index}
    selected["minimax_regret"]=regret[tie].max(axis=0).idxmin()
    ref.T.assign(worst_relative_regret=regret.max(axis=0)).to_csv(T/"censor_source_grid.csv")
    output=frame[["cohort","cut","unit","age","y"]].copy()
    for label,arm in selected.items():output[label]=frame[arm]
    output["BASE"]=base[0];output["CLOCK_PRIOR"]=clock[0];output["HALF_H2"]=(base[2]+clock[2])/2
    output.to_csv(T/"censor_predictions.csv.gz",index=False)
    rows=[]
    for (cohort,cut),g in output.groupby(["cohort","cut"]):
        for label in output.columns[5:]:
            se=(g[label]-g.y)**2;mean=se.groupby(g.unit).mean().mean()
            rows.append((cohort,cut,label,selected.get(label,label),g.unit.nunique(),len(g),mean,np.sqrt(mean)))
    pd.DataFrame(rows,columns=["cohort","cut","policy","selected_grid","n_engines","n_endpoints","mse","rmse"]).to_csv(T/"censor_results.csv",index=False)
    import json
    (T/"censor_selection.json").write_text(json.dumps(selected,indent=2))
    print(selected,flush=True)

if __name__=="__main__":main()
