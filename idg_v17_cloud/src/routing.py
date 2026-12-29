from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import os
import pickle
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"idg_v16/src"))
import routing_exp as old
OUT=ROOT/"out/routing"
SCENARIOS=("IID","COV","NOISE_REVERSE","OUTLIER","HIDDEN_FLIP")
BUDGETS=(0.,.1,.2,.4,1.)
ARMS=("LIGHT","VALID_SINGLE","FIXED_TWO","FIXED_HALF","GLOBAL_SCALE","SHRINK_DISAGREE","SHRINK_CHEAP","CONT_TWO")

def draw(d,role,condition,n=4096):
    rg=old.rng("IDG17-routing",d.ds,role,condition)
    x=rg.uniform(-1,1,(n,8))
    if condition=="COV":
        x[:,0]=2*np.sqrt((x[:,0]+1)/2)-1
    mean=2*x[:,0]+np.sin(np.pi*x[:,1])+.5*x[:,2]**2+.5*x[:,3]*x[:,4]
    sd=(np.full(n,.4) if d.e.startswith("SYM") else
        .15+.75/(1+np.exp((3 if condition=="NOISE_REVERSE" else -3)*x[:,0])))
    y=(mean+sd*rg.standard_normal(n)-d.center)/d.sd
    if condition=="OUTLIER":
        y+=rg.binomial(1,.06,n)*rg.normal(0,2.5,n)
    return x,y

def branches(rt,cfg,x):
    z,path,X,D=rt.cached(x)
    scores={name:old.calc(name,rt,z,path,X,cfg)[:3] for name in ("VALID_SINGLE","FIXED_TWO","CONT_TWO")}
    dis=np.abs(D[:,0]-D[:,1])
    cheap=cfg["cheap"].predict(old.cheap(z,path))[:,-1]
    return path[-1],D,scores,dis,cheap

def train_scales(b,y,D,scores,actual,cheap):
    score,_,which=scores["FIXED_TWO"]
    delta=D[np.arange(len(y)),which]
    cuts=[np.quantile(col,[.25,.50,.75]) for col in (actual,cheap)]
    fits={}
    for budget in BUDGETS:
        chosen=old.p.select(score,budget)
        ss=delta[chosen]; yy=(y-b)[chosen]
        total=np.dot(ss,ss); numerator=np.dot(ss,yy)
        glob=float(np.clip(numerator/max(total,1e-12),0,1)) if chosen.any() else 0.
        group_scales=[]
        for col,cut in zip((actual,cheap),cuts):
            grp=np.digitize(col[chosen],cut)
            prior_energy=.25*total/4
            values=[]
            for j in range(4):
                dd=ss[grp==j];rr=yy[grp==j]
                values.append(float(np.clip((dd@rr+prior_energy*glob)/max(1e-12,dd@dd+prior_energy),0,1)))
            group_scales.append(values)
        fits[budget]=(glob,*group_scales)
    return fits,cuts

def run_seed(seed):
    old.setup();rows=[];fitlog=[];raw={}
    for env in old.ENV:
        rt=old.Runtime(seed,env)
        cfg=pickle.loads((old.O/f"config_{seed}_{env}.pkl").read_bytes())
        x,y=draw(rt.d,"calibrate","IID")
        b,D,S,dis,cheap=branches(rt,cfg,x)
        fits,cuts=train_scales(b,y,D,S,dis,cheap)
        fitlog.append({"env":env,"cuts":[k.tolist() for k in cuts],"scales":fits})
        for scenario in SCENARIOS:
            x,y=draw(rt.d,"evaluation",scenario)
            b,D,S,dis,cheap=branches(rt,cfg,x)
            if scenario=="HIDDEN_FLIP":
                y=2*b-y
            for budget in BUDGETS:
                glob,exact,proxy=fits[budget]
                for arm in ARMS:
                    if arm=="LIGHT":
                        pred=b; active=np.zeros(len(y),bool); calls=0
                    else:
                        key=arm if arm in S else "FIXED_TWO"
                        score,t,which=S[key]
                        active=old.p.select(score,budget)
                        if arm=="GLOBAL_SCALE": t=glob
                        if arm=="FIXED_HALF": t=.5
                        if arm=="SHRINK_DISAGREE": t=np.asarray(exact)[np.digitize(dis,cuts[0])]
                        if arm=="SHRINK_CHEAP": t=np.asarray(proxy)[np.digitize(cheap,cuts[1])]
                        pred=b+active*t*D[np.arange(len(b)),which]
                        # Exact disagreement requires two correction-head outputs on selected rows.
                        calls=int(active.sum())*(2 if arm=="SHRINK_DISAGREE" else 1)
                    rows.append((seed,env,scenario,budget,arm,len(y),float(np.mean((pred-y)**2)),
                                 float(np.mean(np.abs(pred-y))),float(active.mean()),calls/len(y)))
                    if scenario=="IID" and budget==.2 and arm in ("VALID_SINGLE","SHRINK_DISAGREE","SHRINK_CHEAP"):
                        raw[env+"_"+arm]=pred
                        raw[env+"_y"]=y
    pd.DataFrame(rows,columns=["seed","env","scenario","budget","arm","n","mse","mae","active_rate","correction_heads_per_row"]).to_csv(OUT/f"metrics_{seed}.csv",index=False)
    (OUT/f"scales_{seed}.json").write_text(json.dumps(fitlog))
    np.savez_compressed(OUT/f"paired_{seed}.npz",**raw)
    return seed

if __name__=="__main__":
    seeds=list(range(300,316))
    if os.getenv("IDG17_REFIT") != "1":
        seeds=[s for s in seeds if not (OUT/f"paired_{s}.npz").exists()]
    with ProcessPoolExecutor(max_workers=int(os.getenv("IDG17_ROUTING_WORKERS","2"))) as pool:
        for s in pool.map(run_seed,seeds): print("routing",s,flush=True)
