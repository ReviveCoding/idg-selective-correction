"""Frozen FD002 transfer, two-factor causal preprocessing interventions and censored audits."""
from pathlib import Path
import hashlib, io, json, pickle, zipfile
import numpy as np
import pandas as pd
import rul13  # module owning the frozen Feats class
from core13 import seed, rng
ROOT=Path(__file__).resolve().parents[1];V15=ROOT.parent/'idg_v15';OUT=ROOT/'out'/'engine';OUT.mkdir(parents=True,exist_ok=True)
model=pickle.loads((V15/'input/frozen/FD002.pkl').read_bytes())
policy=pickle.loads((V15/'out/engines/FD002.pkl').read_bytes())
tr=model['tr']; centers=tr.cl.cluster_centers_;code=np.round(centers[:,2]*tr.os[2]+tr.om[2],6)
priorrows=pd.read_csv(V15/'out/engines/predictions.csv.gz')
def raw(d,split):return np.loadtxt(V15/'input/classic'/f'{split}_{d}.txt')
def group(a):
    q=(a[:,2:4]-tr.om[:2])/tr.os[:2]
    return ((q[:,None,:]-centers[None,:,:2])**2).sum(2).argmin(1)
def canon(a):
    b=a.copy();b[:,4]=code[group(a)];return b
def evaluate_inputs(a,mode):
    if mode=='RAW':return tr.transform(a)
    ca=canon(a)
    if mode=='BOTH':return tr.transform(ca)
    x,h,g=tr.transform(ca if mode=='GROUP_ONLY' else a)
    ref=a if mode=='GROUP_ONLY' else ca
    x[:,2]=h[:,2]=(ref[:,4]-tr.om[2])/tr.os[2]
    return x,h,g
def components(x,h,ages):
    b=model['base'].predict(x); clock=model['isoc'].predict(model['clock'].predict(h));pa=model['isoa'].predict(ages)
    dic={'BASE':b,'CLOCK_ONLY':clock}
    for j,(k,q) in enumerate([('SIGNED',np.zeros(len(b))),('AGE_PRIOR',pa),('CLOCK_PRIOR',clock)]):
        f=np.column_stack((x,b,q,q-b if j else np.zeros(len(b))))
        dic[k]=np.maximum(0,b+policy['gamma'][j]*model['res'][k].predict(f))
    return dic
def select_arm(x,age,p):
    f=np.column_stack((age/100,p['BASE']/100,x[:,:3]));s=np.stack([policy['models'][j].predict(f) for j in [0,2]],1)
    c=s.argmax(1);g=s[np.arange(len(c)),c];ii=np.argsort(-g,kind='stable')[:int(len(g)*.2)];act=ii[g[ii]>0]
    pred=p['BASE'].copy();pred[act]=np.stack((p['SIGNED'],p['CLOCK_PRIOR']),1)[act,c[act]]
    return pred,len(act)
def points(a,kind,cohort):
    unique=np.unique(a[:,0]).astype(int);ix=[];ys=[]
    for u in unique:
        indices=np.flatnonzero(a[:,0]==u);n=len(indices)
        if kind in ('OFFICIAL','LATE'):j=n-1
        elif kind=='EARLY':j=int(.5*(n-1))
        elif kind=='HIST':j=int((n-1)*rng('phm08-cut','PHM08',int(u)).uniform(.4,.85))
        elif kind=='SRC':j=int((n-1)*rng('rul-cut','FD002',int(u)).uniform(.4,.85))
        else:j=int((n-1)*rng('v16-FD004-cut',int(u)).uniform(.4,.85))
        ix.append(indices[j]);ys.append(n-j-1)
    y=np.asarray(ys,dtype=float)
    if kind=='OFFICIAL':y=np.loadtxt(V15/'input/classic'/f'RUL_{cohort}.txt')[unique-1]
    if kind in ['LATE','EARLY']:y[:]=np.nan
    return unique,np.asarray(ix),y
def evaluate(a,cohort,mode,queries,alpha):
    grouped={kind:[] for kind in queries}
    unit_list=np.unique(a[:,0]);parts=[unit_list[i:i+14] for i in range(0,len(unit_list),14)]
    for part in parts:
        block=a[np.isin(a[:,0],part)];x,h,g=evaluate_inputs(block,mode);starts=np.r_[0,np.where(np.diff(block[:,0])!=0)[0]+1]
        for kind in queries:
            us,ix,y=points(block,kind,cohort);ages=block[ix,1]; windows=[np.arange(max(st,j-14),j+1) for st,j in zip(starts,ix)];needed=np.concatenate(windows); ends=np.cumsum([len(w) for w in windows])-1
            cp=components(x[needed],h[needed],block[needed,1]);p={k:v[ends] for k,v in cp.items()}
            eol=cp['CLOCK_PRIOR']+block[needed,1]
            for k in [5,15]:p[f'FAILURE_MED{k}']=np.maximum(0,[np.median(eol[end-min(k,len(w))+1:end+1])-age for end,w,age in zip(ends,windows,ages)])
            grouped[kind].append((us,ages,y,x[ix,:3].copy(),p))
    rows=[]
    for kind,blocks in grouped.items():
        us,ages,y,ops=[np.concatenate([d[j] for d in blocks]) for j in range(4)];p={k:np.concatenate([d[4][k] for d in blocks]) for k in blocks[0][4]}
        p['SEL_BOTH'],calls=select_arm(ops,ages,p);p['HALF_BLEND']=.5*(p['BASE']+p['CLOCK_PRIOR']);p['SOURCE_BLEND']=p['BASE']+alpha*(p['CLOCK_PRIOR']-p['BASE'])
        for arm,pred in p.items():rows.append(pd.DataFrame(dict(cohort=cohort,cut=kind,mode=mode,unit=us,age=ages,y=y,arm=arm,p=pred,calls=(calls if arm=='SEL_BOTH' else np.nan))))
    return pd.concat(rows,ignore_index=True)
def fingerprint(a):
    d={}
    for u in np.unique(a[:,0]).astype(int):
        z=np.round(a[a[:,0]==u][:8,5:],5);z[z==0]=0
        d[u]=hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
    return d

def main():
    s=raw('FD002','train');val=s[np.isin(s[:,0],model['valid_units'])]
    vv=evaluate(val,'FD002_VALID','BOTH',['SRC'],0);wide=vv.pivot(index=['unit','y'],columns='arm',values='p')
    b=wide.BASE.to_numpy();d=wide.CLOCK_PRIOR.to_numpy()-b;y=wide.index.get_level_values('y').to_numpy();alpha=float(np.clip(np.dot(y-b,d)/max(1e-15,np.dot(d,d)),0,1))
    datasets={k:raw(k,'test') for k in ['FD001','FD002','FD003','FD004']}
    datasets['FD004_COMPLETE']=raw('FD004','train')
    with zipfile.ZipFile(V15/'input/phm08.zip') as f:
        for k,n in [('PHM08','train'),('PHM08_TEST','test'),('PHM08_FINAL','final_test')]:datasets[k]=np.loadtxt(f.open(n+'.txt'))
    hashes={k:set(fingerprint(a).values()) for k,a in {'SOURCE_TRAIN':s,**datasets}.items()};overlaps=[]
    for j,(k,h) in enumerate(hashes.items()):
        for l in list(hashes)[:j]:overlaps.append([k,l,len(h&hashes[l])])
    dfov=pd.DataFrame(overlaps,columns=['left','right','identical_8_cycle_sensor_prefixes']);dfov.to_csv(OUT/'overlap.csv',index=False)
    checks=[];frames=[]
    for k,a in datasets.items():
        print('evaluating',k,flush=True)
        blind=k in ['PHM08_TEST','PHM08_FINAL'];hist=k=='PHM08';qs=(['EARLY','LATE'] if blind else ['HIST'] if hist else ['FRESH_CUT'] if k=='FD004_COMPLETE' else ['OFFICIAL'])
        for mode in (['RAW','GROUP_ONLY','FEATURE_ONLY','BOTH'] if ('PHM' in k) else ['RAW','BOTH']):
            frames.append(evaluate(a,k,mode,qs,alpha))
        x=group(a);g=tr.cl.predict((a[:,2:5]-tr.om)/tr.os);checks.append(dict(cohort=k,nrows=len(a),nengine=len(set(a[:,0])),change=float(np.mean(x!=g))))
    # Apply two independent code changes to another labeled fleet; inverse-free group reconstruction uses source centroids only.
    a=datasets['FD004_COMPLETE'];alt=np.rint(a[:,2]).astype(int)
    for n,mp in [('PHM_ENCODING',{0:100,10:20,20:0,25:80,35:60,42:40}),('PERM_ENCODING',{0:0,10:100,20:60,25:20,35:80,42:40})]:
        ar=a.copy();ar[:,4]=[mp[k] for k in alt]
        for mode in ['RAW','BOTH']:frames.append(evaluate(ar,n,mode,['FRESH_CUT'],alpha))
    pred=pd.concat(frames,ignore_index=True);pred.to_csv(OUT/'predictions.csv.gz',index=False)
    known=pred.dropna(subset=['y']).copy();known['sq']=(known.y-known.p)**2;known['ae']=np.abs(known.y-known.p)
    sums=known.groupby(['cohort','cut','mode','arm']).agg(n=('p','size'),mse=('sq','mean'),mae=('ae','mean')).reset_index();sums['rmse']=np.sqrt(sums.mse);sums.to_csv(OUT/'metrics.csv',index=False)
    blind=pred[pred.cut.isin(['EARLY','LATE'])].pivot(index=['cohort','mode','unit','arm'],columns='cut',values=['p','age']);bd=(blind['p']['EARLY']-blind['p']['LATE']-(blind['age']['LATE']-blind['age']['EARLY']));blind['sq']=bd**2
    br=pd.DataFrame({'sq':bd**2,'err':bd,'early_below_observed':blind['p']['EARLY']<blind['age']['LATE']-blind['age']['EARLY']}).reset_index()
    br.to_csv(OUT/'blind_pairs.csv.gz',index=False);bs=br.groupby(['cohort','mode','arm']).agg(n=('sq','size'),mse=('sq','mean'),bias=('err','mean'),early_below_observed=('early_below_observed','mean')).reset_index();bs['rmse']=np.sqrt(bs.mse);bs.to_csv(OUT/'blind_metrics.csv',index=False)
    src=known[(known.cohort=='FD002')&(known['mode']=='BOTH')];uu=np.sort(src.unit.unique());order=np.argsort([seed('engine-conformal-fold','FD002',int(u)) for u in uu]);cal_u=uu[order[::2]]
    iv=[]
    for arm,t in known.groupby('arm'):
        r=np.sort(src[(src.arm==arm)&src.unit.isin(cal_u)].ae);qt=r[int(np.ceil(.9*(len(r)+1)))-1]
        for (k,m),dk in t.groupby(['cohort','mode']):
            if k=='FD002':dk=dk[~dk.unit.isin(cal_u)]
            lo=np.maximum(0,dk.p-qt);hi=dk.p+qt;iv.append(dict(arm=arm,cohort=k,mode=m,n=len(dk),radius=qt,coverage=((lo<=dk.y)&(dk.y<=hi)).mean(),width=(hi-lo).mean(),interval_score=(hi-lo+20*np.maximum(0,np.maximum(lo-dk.y,dk.y-hi))).mean()))
    pd.DataFrame(iv).to_csv(OUT/'intervals.csv',index=False);pd.DataFrame(checks).to_csv(OUT/'condition_groups.csv',index=False)
    hist=known.query("cohort=='PHM08' and mode=='RAW'"); orig=priorrows.query("source=='FD002' and target=='PHM08'");chk=hist.merge(orig,on=['unit','arm'],suffixes=('_a','_b'));maxerr=np.max(np.abs(chk.p_a-chk.p_b));assert maxerr<1e-7
    test=known[(known['mode']=='BOTH')&known.cohort.isin(['FD004_COMPLETE','PHM_ENCODING','PERM_ENCODING'])].pivot(index=['unit','arm'],columns='cohort',values='p');err=(test.max(axis=1)-test.min(axis=1)).max();assert err<1e-8
    (OUT/'checks.json').write_text(json.dumps(dict(validation_blend=alpha,n_source_blend=len(wide),n_source_interval_calibration=len(cal_u),archived_replay_max_error=maxerr,representation_invariance_max_error=err,duplicate_pairs=int(dfov.identical_8_cycle_sensor_prefixes.sum()))))
if __name__=='__main__':main()
