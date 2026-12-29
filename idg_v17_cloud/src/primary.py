"""Seven predeclared paired tests. Family-wise error is controlled by Holm."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]; O=ROOT/"out"; DST=O/"summary"

def test(test_id,area,metric,candidate,reference,frame,unit,lower=True,den=None):
    a=frame[candidate].to_numpy(float); b=frame[reference].to_numpy(float); n=len(a)
    counts=np.ones(n) if den is None else frame[den].to_numpy(float)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(counts>0)
    diff=b-a if lower else a-b
    mean=lambda x:x.sum()/counts.sum()
    observed=abs(diff.sum())
    rng=np.random.default_rng(int.from_bytes(sha256(("17-primary-"+test_id).encode()).digest()[:8],"little"))
    tail=0; eps=1e-12*max(1.,observed)
    if n<=16:
        permutations=2**n
        for start in range(0,permutations,1024):
            signs=2*((np.arange(start,min(permutations,start+1024))[:,None]>>np.arange(n))&1)-1
            tail+=int((np.abs(signs@diff)>=observed-eps).sum())
        p=tail/permutations
    else:
        permutations=32767
        for start in range(0,permutations,512):
            signs=2*rng.integers(0,2,(min(permutations-start,512),n),dtype=np.int8)-1
            tail+=int((np.abs(signs@diff)>=observed-eps).sum())
        p=(1+tail)/(1+permutations)
    boots=[]
    for start in range(0,5000,250):
        ix=rng.integers(n,size=(250,n))
        boots.extend(diff[ix].sum(1)/counts[ix].sum(1))
    ci=np.quantile(boots,[.025,.975])
    return {"id":test_id,"setting":area,"metric":metric,"candidate":candidate,"reference":reference,
            "candidate_value":mean(a),"reference_value":mean(b),"gain":mean(diff),"relative_gain_pct":100*mean(diff)/mean(b),
            "ci_low":ci[0],"ci_high":ci[1],"p_raw":p,"n_units":n,"unit":unit,"wins":int((diff>1e-13).sum()),
            "ties":int((np.abs(diff)<=1e-13).sum()),"permutations":permutations,"bootstrap":5000}

def run():
    d=pd.concat([pd.read_csv(p) for p in sorted((O/"direction").glob("metrics_*.csv"))],ignore_index=True)
    s=pd.concat([pd.read_csv(p) for p in sorted((O/"routing").glob("metrics_*.csv"))],ignore_index=True)
    assert len(d)==32*7*12 and len(s)==16*4*5*5*8
    d.groupby(["seed_group","profile","arm"]).agg(mse=("mse","mean"),mae=("mae","mean"),n_seeds=("seed","nunique")).reset_index().to_csv(DST/"direction_by_profile.csv",index=False)
    s.groupby(["scenario","budget","arm"]).agg(mse=("mse","mean"),mae=("mae","mean"),active_rate=("active_rate","mean"),correction_heads_per_row=("correction_heads_per_row","mean"),seeds=("seed","nunique")).reset_index().to_csv(DST/"routing_by_budget.csv",index=False)
    s.groupby(["env","scenario","budget","arm"]).agg(mse=("mse","mean"),mae=("mae","mean"),active_rate=("active_rate","mean"),
            correction_heads_per_row=("correction_heads_per_row","mean")).reset_index().to_csv(DST/"routing_by_environment.csv",index=False)
    dm=d[(d.seed_group=="new")&(d.profile=="MIX")].pivot(index="seed",columns="arm",values="mse")
    assert list(dm.index)==list(range(700,716))
    dd=[("D1","CONVEX_THREE","DIRECT_ONE"),("D2","CONVEX_THREE","CONVEX_TWO"),("D3","STRONG_PLUS_THREE","CONVENTIONAL_VALID")]
    rows=[test(k,"New synthetic MIX","MSE",a,b,dm,"independent model seed") for k,a,b in dd]
    e=pd.read_csv(O/"engine/predictions.csv.gz")
    em=e[(e.cohort=="FD004") & (e.cut=="OFFICIAL")].set_index("unit")
    errs=em.loc[:,["BASE","CLOCK_PRIOR","SOURCE_EWMA"]].sub(em.y,axis=0)**2
    for k,ref in [("R1","BASE"),("R2","CLOCK_PRIOR")]:
        rows.append(test(k,"FD004 official","MSE (cycles squared)","SOURCE_EWMA",ref,errs,"engine"))
    v=pd.read_csv(O/"vision/per_drive.csv.gz",dtype={"drive":str});v=v[v.cohort=="FRESH36"].copy();v["utility"]=v.tp-.25*v.fp
    vm=v.pivot(index="drive",columns="arm",values="utility")
    vm["images"]=v.groupby("drive").images.first()
    chosen=json.loads((O/"vision/selection.json").read_text())["arm"]
    rows.append(test("V1","KITTI FRESH36","(TP - 0.25 FP) / image",chosen,"INCUMBENT",vm,"physical drive",lower=False,den="images"))
    sm=s[(s.scenario=="IID")&np.isclose(s.budget,.2)].groupby(["seed","arm"]).mse.mean().unstack()
    rows.append(test("S1","Synthetic IID, four environments","MSE","SHRINK_DISAGREE","VALID_SINGLE",sm,"frozen prefix seed"))
    t=pd.DataFrame(rows)
    order=t.p_raw.sort_values(kind="stable").index
    sorted_adj=np.minimum(1,np.maximum.accumulate(t.loc[order,"p_raw"].to_numpy()*np.arange(len(t),0,-1)))
    t.loc[order,"p_holm"]=sorted_adj
    t["result"]=np.where(t.p_holm>=.05,"unresolved",np.where(t.gain>0,"improves","worsens"))
    ids=["D1","D2","D3","V1","R1","R2","S1"]
    t=t.set_index("id").loc[ids].reset_index()
    t.to_csv(DST/"primary.csv",index=False)
    print(t[["id","gain","relative_gain_pct","ci_low","ci_high","p_raw","p_holm","wins","result"]].to_string(index=False))
if __name__=="__main__":run()
