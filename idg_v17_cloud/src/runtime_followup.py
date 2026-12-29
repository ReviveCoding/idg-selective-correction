from pathlib import Path
import json
import os
import pickle
import time
import numpy as np
import pandas as pd

from routing import old, ROOT, OUT, draw, branches

def lazy(rt,cfg,x,name,fit,cuts):
    z,path=rt.light(x)
    base=path[-1].copy()
    X=rt.features(z,path)
    key=name if name in ("VALID_SINGLE","CONT_TWO") else "FIXED_TWO"
    scores,t,k,_=old.calc(key,rt,z,path,X,cfg)
    active=old.p.select(scores,.2)
    ix=np.flatnonzero(active)
    used=0
    def correction(idx,j):
        nonlocal used
        used+=len(idx)
        return rt.correction({a:b[idx] for a,b in z.items()},tuple(v[idx] for v in path),j)
    if not len(ix):return base,used
    if name=="SHRINK_DISAGREE":
        vals=np.column_stack([correction(ix,j) for j in (0,1)])
        delta=vals[np.arange(len(ix)),k[ix]]
        w=np.asarray(fit[1])[np.digitize(np.abs(vals[:,0]-vals[:,1]),cuts[0])]
        base[ix]+=w*delta
    else:
        scale=np.ones(len(x)) if name!="CONT_TWO" else t.copy()
        if name=="SHRINK_CHEAP":
            zz={a:b[ix] for a,b in z.items()};pp=tuple(v[ix] for v in path)
            disagreement=cfg["cheap"].predict(old.cheap(zz,pp))[:,-1]
            scale[ix]=np.asarray(fit[2])[np.digitize(disagreement,cuts[1])]
        for j in (0,1):
            ids=ix[k[ix]==j]
            if len(ids): base[ids]+=scale[ids]*correction(ids,j)
    return base,used

def main():
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    old.setup();seed=300;batch=128;rows=[]
    paths=json.loads((OUT/f"scales_{seed}.json").read_text())
    by_env={f["env"]:f for f in paths}
    names=["VALID_SINGLE","FIXED_TWO","CONT_TWO","SHRINK_DISAGREE","SHRINK_CHEAP"]
    for e in old.ENV:
        f=by_env[e];fit=f["scales"]["0.2"];cuts=f["cuts"]
        rt=old.Runtime(seed,e);cfg=pickle.loads((old.O/f"config_{seed}_{e}.pkl").read_bytes())
        x,y=draw(rt.d,"timing17","IID",40*batch)
        ref,D,ss,dis,proxy=branches(rt,cfg,x)
        expected={}
        for name in names:
            key=name if name in ss else "FIXED_TWO"
            sc,t,k=ss[key];act=old.p.select(sc,.2);tt=t
            if name=="SHRINK_DISAGREE":tt=np.asarray(fit[1])[np.digitize(dis,cuts[0])]
            if name=="SHRINK_CHEAP":tt=np.asarray(fit[2])[np.digitize(proxy,cuts[1])]
            expected[name]=ref+act*tt*D[np.arange(len(ref)),k]
            lazy(rt,cfg,x[:batch],name,fit,cuts)
        rng=np.random.default_rng(1771)
        for i in range(40):
            sl=slice(i*batch,(i+1)*batch)
            for name in rng.permutation(names):
                start=time.perf_counter_ns()
                pred,used=lazy(rt,cfg,x[sl],name,fit,cuts)
                ms=(time.perf_counter_ns()-start)/1e6
                err=np.abs(expected[name][sl]-pred).max()
                assert err<4e-5,(e,name,i,err)
                rows.append((e,name,i,batch,used,ms,float(np.mean((y[sl]-pred)**2)),err))
    frame=pd.DataFrame(rows,columns=["env","arm","repeat","batch_size","head_evals","ms","mse","max_output_error"])
    d=ROOT/"out/diagnostics";frame.to_csv(d/"timing_batches.csv",index=False)
    for cols,dest in [(["env","arm"],"timing_by_env.csv"),(["arm"],"timing_pooled.csv")]:
        frame.groupby(cols).agg(batches=("ms","size"),p50_ms=("ms","median"),p95_ms=("ms",lambda s:s.quantile(.95)),
                                mean_head_evals=("head_evals","mean"),mse=("mse","mean"),max_output_error=("max_output_error","max")).reset_index().to_csv(d/dest,index=False)
    print("Verified",len(frame),"timed predictions")
if __name__=="__main__":main()
