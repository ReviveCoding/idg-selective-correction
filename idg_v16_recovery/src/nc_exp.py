"""Independent N-CMAPSS validation using native physical sensors per completed flight."""
from pathlib import Path
import json,hashlib,numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
ROOT=Path(__file__).resolve().parents[1];I=ROOT/'input';O=ROOT/'out'/'nc';O.mkdir(exist_ok=True,parents=True)
def load_samples():
    if (I/'nc_samples.npz').is_file(): return np.load(I/'nc_samples.npz')
    import h5py
    src=json.loads((I/'nc_source.json').read_text());info={};saved={}
    with h5py.File(I/src['file']) as f:
        for s in ['dev','test']:
            keys=['A','W','X_s','Y'];out={k:[] for k in keys};n=len(f['A_'+s])
            for i in range(0,n,120000):
                for k in keys:out[k].append(f[k+'_'+s][i:min(n,i+120000):12].astype('f'))
            for k in keys:saved[s+'_'+k]=np.concatenate(out[k])
            info[s]={'original_rows':n,'sampled_rows':len(saved[s+'_Y']),'units':np.unique(saved[s+'_A'][:,0]).astype(int).tolist()}
        for k in ['A_var','W_var','X_s_var']:
            info[k]=[v.decode().strip() if isinstance(v,bytes) else str(v) for v in np.asarray(f[k]).ravel()] if k in f else []
    assert not(set(info['dev']['units'])&set(info['test']['units']))
    (O/'sampling.json').write_text(json.dumps(info,indent=2));np.savez_compressed(I/'nc_samples.npz',**saved);return np.load(I/'nc_samples.npz')
def blocks(data,s):
    A,W,X,Y=[data[s+'_'+k] for k in ['A','W','X_s','Y']]; out=[]
    for u in sorted(np.unique(A[:,0])):
        jj=np.flatnonzero(A[:,0]==u)
        for cy in sorted(np.unique(A[jj,1])):
            ix=jj[A[jj,1]==cy]; ys=np.unique(Y[ix]);assert len(ys)==1
            out.append((int(u),int(cy),W[ix],X[ix],float(ys[0])))
    return out
def poly(z):return np.column_stack((z,z*z,*[z[:,j]*z[:,k] for j in range(z.shape[1]) for k in range(j)]))
def models(train,query):
    early=[t for t in train if t[1]<=min(q[1] for q in train if q[0]==t[0])+4]
    W=np.concatenate([v[2] for v in early]).astype(float);X=np.concatenate([v[3] for v in early]).astype(float)
    idx=np.linspace(0,len(W)-1,min(len(W),16000)).astype(int);W,X=W[idx],X[idx]
    mw,sw=W.mean(0),np.maximum(W.std(0),1e-6);z=(W-mw)/sw
    fit=Ridge(alpha=25).fit(poly(z),X);km=KMeans(n_clusters=6,random_state=1606,n_init=4).fit(z)
    means=np.stack([X[km.labels_==k].mean(0) for k in range(6)])
    def tofeatures(blk):
        out={k:[] for k in ['RAW','OPS','POLY','BIN','AUG']};prev={}
        for u,c,w,x,y in blk:
            w=(w.astype(float)-mw)/sw;x=x.astype(float)
            rp=x-fit.predict(poly(w));rb=x-means[km.predict(w)]
            def ss(z):return np.r_[z.mean(0),z.std(0)]
            bundles={'RAW':ss(x),'OPS':np.r_[ss(x),ss(w)],'POLY':ss(rp),'BIN':ss(rb),'AUG':np.r_[ss(x),ss(rp),ss(w)]}
            for k,f in bundles.items():
                baseline=prev.setdefault((u,k),f);out[k].append(np.r_[c,f,f-baseline])
        return {k:np.stack(v) for k,v in out.items()}
    tr,te=tofeatures(train),tofeatures(query);y=np.array([t[4] for t in train]);uc=np.array([t[0] for t in train]);weight=np.array([1/np.sum(uc==u) for u in uc]);weight/=weight.mean()
    q={}
    for k in tr:
        model=HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=7,min_samples_leaf=12,l2_regularization=5,learning_rate=.065,early_stopping=False,random_state=1650).fit(tr[k],y,sample_weight=weight)
        q[k]=np.maximum(0,model.predict(te[k]))
    iso=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(tr['RAW'][:,0],y,sample_weight=weight)
    q['AGE']=iso.predict(te['RAW'][:,0]);q['HALF']=.5*(q['OPS']+q['AUG'])
    return pd.DataFrame(dict(unit=[t[0] for t in query],cycle=[t[1] for t in query],y=[t[4] for t in query],**q))
def scores(d):
    rr=[]
    for k in [c for c in d if c not in ['unit','cycle','y']]:
        err=d[k]-d.y;eng=err.pow(2).groupby(d.unit).mean()
        rr.append((k,np.sqrt(eng.mean()),np.sqrt((err**2).mean()),np.abs(err).groupby(d.unit).mean().mean(),len(eng),len(d)))
    return pd.DataFrame(rr,columns=['arm','engine_balanced_rmse','cycle_pooled_rmse','engine_balanced_mae','n_units','n_cycles'])
def main():
    data=load_samples();dev=blocks(data,'dev');te=blocks(data,'test')
    pieces=[]
    for u in sorted(set(t[0] for t in dev)):
        pieces.append(models([t for t in dev if t[0]!=u],[t for t in dev if t[0]==u]))
    oof=pd.concat(pieces,ignore_index=True);candidates=scores(oof);best=candidates.sort_values('engine_balanced_rmse').iloc[0].arm
    diff=oof.AUG-oof.OPS;wt=1/oof.groupby('unit').unit.transform('size');alpha=np.clip(np.sum(wt*diff*(oof.y-oof.OPS))/max(1e-9,np.sum(wt*diff**2)),0,1)
    final=models(dev,te);final['DEV_SELECT']=final[best];final['DEV_BLEND']=final.OPS+alpha*(final.AUG-final.OPS)
    final['EOL_MED5']=(final.AUG+final.cycle).groupby(final.unit).transform(lambda s:s.rolling(5,min_periods=1).median())-final.cycle;final['EOL_MED5']=final.EOL_MED5.clip(lower=0)
    oof.to_csv(O/'dev_loo.csv.gz',index=False);candidates.to_csv(O/'dev_loo_metrics.csv',index=False);final.to_csv(O/'test_predictions.csv.gz',index=False);scores(final).to_csv(O/'test_metrics.csv',index=False)
    (O/'selection.json').write_text(json.dumps(dict(dev_winner=best,dev_alpha=float(alpha),test_labels_used_for_selection=False)))
if __name__=='__main__':main()
