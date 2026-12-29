"""Calibrate direction-aware corrections against direct and conventional supervised baselines."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import json
import pickle
import sys
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/"idg_v16/src"))
import direction_exp as old
OUT=ROOT/"out/direction"
EXPERTS=("SIGNED","UP_DOWN","DOWN_UP")

def sample(seed, role, n, profile, base, center, scale):
    x,y = old.raw(seed,role,n)
    q = base.predict(x)
    z=.5*np.tanh(3*x[:,0]); k=.5*np.sqrt(1-np.tanh(3)/3)
    random=old.gen("profile",seed,role)
    types={"NONE":0,"SPATIAL_PLUS":1,"SPATIAL_MINUS":2,"CONST_PLUS":3,"CONST_MINUS":4}
    if profile=="NEG_HEAVY": ids=random.choice(5,n,p=[.12,.06,.62,.05,.15])
    elif profile=="MIX": ids=random.integers(0,5,n)
    else: ids=np.full(n,types[profile])
    q=q+np.choose(ids,[np.zeros(n),z,-z,np.full(n,k),np.full(n,-k)])
    f=np.column_stack((x,q)).astype("float32")
    return f,((y-center)/scale).astype("float32")

def frozen(f,states,gates,single):
    x=torch.from_numpy(f[:,:-1]); q=torch.from_numpy(f[:,-1])
    with torch.inference_mode():
        outputs=[old.net(arm,*old.unpack(states[arm]),x,q)[3].numpy() for arm in (*EXPERTS,"DIRECT_ONE")]
    values=np.column_stack([np.zeros(len(f)),*[g.predict(f) for g in gates]])
    components=np.column_stack(outputs[:3])
    return {"GBRT":f[:,-1].astype(float),"DIRECT_ONE":outputs[-1].astype(float),
            "VALID_SINGLE":components[:,single].astype(float),
            "BLIND_GATE3":components[np.arange(len(f)),values.argmax(1)].astype(float)}

def stack(matrix,y):
    n=matrix.shape[1]
    centered=matrix-matrix[:,[0]]
    target=y-matrix[:,0]
    gram=centered.T@centered/len(y); cross=centered.T@target/len(y)
    opt=minimize(lambda w:float(w@gram@w-2*w@cross),np.full(n,1/n),
                 jac=lambda w:2*(gram@w-cross),bounds=[(0,1)]*n,
                 constraints=[{"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones(n)}],
                 method="SLSQP",options={"ftol":1e-14,"maxiter":150})
    if not opt.success:raise RuntimeError(opt.message)
    w=np.clip(opt.x,0,1)
    return w/w.sum()

def spline_features(f,spline):
    x=f[:,:-1].astype(float)
    u,v=np.triu_indices(x.shape[1],k=1)
    return np.column_stack((spline.transform(x),x[:,u]*x[:,v],f[:,-1]))

def run_seed(seed):
    old.setup()
    model_dir=old.OUT if seed<700 else OUT/"fresh_training"
    base,center,scale,states,steps,gates,single=pickle.loads((model_dir/f"models_{seed}.pkl").read_bytes())
    def dataset(role,n,profile):
        x,y=sample(seed,role,n,profile,base,center,scale)
        return x,y,frozen(x,states,gates,single)
    _,baseline_y,legacy=dataset("untouched_test",4096,"MIX")
    with np.load(model_dir/f"pred_{seed}.npz") as saved:
        names=list(saved["names"]); reference=saved["MIX"]
        np.testing.assert_allclose(baseline_y,reference[:,names.index("y")],rtol=0,atol=1e-6)
        for name,col in legacy.items():
            np.testing.assert_allclose(col,reference[:,names.index(name)],rtol=0,atol=2e-6)
    fx,fy,fp=dataset("17_source_fit",4096,"MIX")
    cx,cy,cp=dataset("17_source_choose",2048,"MIX")
    ax,ay,ap=dataset("17_source_blend",2048,"MIX")
    hgb=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,
                 learning_rate=.055,l2_regularization=4,early_stopping=False,random_state=seed).fit(fx,fy-fx[:,-1])
    spline=SplineTransformer(n_knots=6,degree=3,include_bias=False).fit(fx[:,:-1].astype(float))
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=2.)).fit(spline_features(fx,spline),fy)
    def conventional(x):
        return {"HGB_RESIDUAL":x[:,-1]+hgb.predict(x),"SPLINE_RIDGE":ridge.predict(spline_features(x,spline))}
    chosen=min(conventional(cx).items(),key=lambda kv:np.mean((kv[1]-cy)**2))[0]
    target=(fy-fp["DIRECT_ONE"])**2-(fy-fp["BLIND_GATE3"])**2
    benefit=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,min_samples_leaf=70,l2_regularization=8,
                           early_stopping=False,random_state=seed).fit(fx,target)
    cv_gain=benefit.predict(cx)
    threshold=min([np.inf,.02,.008,.003,.001,0.],key=lambda v:np.mean((cy-np.where(cv_gain>v,cp["BLIND_GATE3"],cp["DIRECT_ONE"]))**2))
    order={"CONVEX_TWO":["DIRECT_ONE","GBRT"],"CONVEX_THREE":["DIRECT_ONE","BLIND_GATE3","GBRT"],
           "STRONG_PLUS_THREE":[chosen,"DIRECT_ONE","BLIND_GATE3","GBRT"]}
    ap.update(conventional(ax))
    w={k:stack(np.column_stack([ap[name] for name in names]),ay) for k,names in order.items()}
    rows=[]; arrays={}
    for profile in old.PROFILES:
        x,y,p=dataset("17_prospective_evaluation",4096,profile)
        p.update(conventional(x));p["CONVENTIONAL_VALID"]=p[chosen]
        p["FIXED_HALF"]=(p["DIRECT_ONE"]+p["BLIND_GATE3"])/2
        p["GAIN_SWITCH"]=np.where(benefit.predict(x)>threshold,p["BLIND_GATE3"],p["DIRECT_ONE"])
        for method,names in order.items():
            p[method]=np.column_stack([p[name] for name in names])@w[method]
        for method,pred in p.items():
            err=pred-y
            rows.append((seed,"new" if seed>=700 else "frozen",profile,method,len(y),np.mean(err**2),np.mean(np.abs(err))))
        if profile=="MIX": arrays={"y":y,**p}
    pd.DataFrame(rows,columns=["seed","seed_group","profile","arm","n","mse","mae"]).to_csv(OUT/f"metrics_{seed}.csv",index=False)
    settings={"seed":seed,"chosen_conventional":chosen,"switch_threshold":(float(threshold) if np.isfinite(threshold) else None),
              "weights":{k:dict(zip(order[k],v.tolist())) for k,v in w.items()},"old_replay_passed":True}
    (OUT/f"settings_{seed}.json").write_text(json.dumps(settings))
    np.savez_compressed(OUT/f"paired_{seed}.npz",**arrays)
    return seed

if __name__=="__main__":
    seeds=[*range(600,616),*range(700,716)]
    if os.getenv("IDG17_REFIT") != "1":
        seeds=[s for s in seeds if not (OUT/f"paired_{s}.npz").is_file()]
    with ProcessPoolExecutor(max_workers=int(os.getenv("IDG17_EVAL_WORKERS","2"))) as pool:
        for seed in pool.map(run_seed,seeds):print("direction",seed,flush=True)
