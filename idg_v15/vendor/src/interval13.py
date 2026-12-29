"""New-seed follow-up after observing the original spline interval instability."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import pandas as pd
from core13 import *
from stack13 import setup,fit as fit_alt,predict
from aux13 import spline,ridge,rp
from inference13 import exact,ci,correction
SP=json.loads((SRC/'interval_followup.json').read_text())
NEW=range(100,116);D=OUT/'interval_supplement'
def verify():
    s=json.loads((ROOT/'interval_seal.json').read_text())
    assert sha((SRC/'interval_followup.json').read_bytes())==s['sha256']
    assert sha((OUT/'analysis/primary_17.csv').read_bytes())==s['original_analysis_sha256']
def raw(m,z):
    x=z['x'];a=spline(x);v=np.maximum(1e-7,rp(m['linear'],a))
    log=np.exp(np.clip(rp(m['log'],a),-20,10))*m['sc']
    return dict(SPLINE_ORIGINAL=v,CONST=np.full(len(v),m['constant']),FLOOR05=np.maximum(v,.05*m['scale']),
                FLOOR15=np.maximum(v,.15*m['scale']),LOG_SPLINE=log)
def quant(y,p,v):
    score=np.abs(y-p)/np.sqrt(v);k=min(len(score),int(np.ceil(.9*(len(score)+1))))-1
    return np.partition(score,k)[k]
def score(y,p,w):
    delta=np.abs(y-p);return 2*w+20*np.maximum(0,delta-w)
def fit(i,e):
    verify();setup();fit_alt(i,e,'ALT');d=Data(i,e);dest=pf(i,e);st=get(dest/'ALT.pkl')
    a=d.make('varFit');sc=d.make('scale')
    m=dict(linear=ridge(spline(a['x']),a['t'],15.),log=ridge(spline(a['x']),np.log(np.maximum(1e-10,a['t'])),15.),
           constant=a['t'].mean(),scale=sc['t'].mean())
    m['sc']=m['scale']/np.exp(np.clip(rp(m['log'],spline(sc['x'])),-20,10)).mean()
    va=d.make('cFit');sa=d.make('cSelect');iv=d.make('interval')
    vp,sp,ip=[predict(st,s['x'],s['q'])[2] for s in (va,sa,iv)]
    vc,ss,ic=[raw(m,z) for z in (va,sa,iv)]
    m['scores']={k:score(sa['y'],sp,quant(va['y'],vp,vc[k])*np.sqrt(ss[k])).mean() for k in vc}
    m['select']=min(m['scores'],key=m['scores'].get);m['q90']={k:quant(iv['y'],ip,ic[k]) for k in ic}
    pk(dest/'interval.pkl',m);jj(dest/'interval.json',dict(selected=m['select'],q90=m['q90'],mean_pair_scale=m['scale'],select_scores=m['scores']))
def release():
    verify();D.mkdir(exist_ok=True);assert not (D/'release.json').exists()
    files={}
    for i in NEW:
        paths=[OUT/f's{i:02d}'/('base.'+s) for s in ('pkl','json')]
        paths+=[pf(i,e)/(n+'.'+s) for e in ENV for n in ['ALT','interval'] for s in ['pkl','json']]
        for p in paths:files[p.relative_to(ROOT).as_posix()]=sha(p.read_bytes())
    jj(D/'release.json',dict(utc=time.time(),files=files,source_sha=sha(Path(__file__).read_bytes())))
def evaluate(i,e):
    verify();assert (D/'release.json').exists();setup();dest=pf(i,e);d=Data(i,e);st=get(dest/'ALT.pkl');m=get(dest/'interval.pkl');rows=[]
    for role in TEST:
        z=d.make(role,evaluate=True);p=predict(st,z['x'],z['q'])[2];bins=np.digitize(z['x'][:,0],[-.5,0,.5])
        preds=raw(m,z);save=dict(y=z['y'],t=z['t'],point=p,x1=z['x'][:,0])
        for name in SP['arms']:
            k=m['select'] if name=='SELECT_SCORE' else name;v=preds[k];w=m['q90'][k]*np.sqrt(v);cover=(np.abs(z['y']-p)<=w)
            rows.append(dict(rep=i,env=e,role=role,arm=name,chosen=k,interval_score=score(z['y'],p,w).mean(),coverage=cover.mean(),
                worst=min(cover[bins==j].mean() for j in range(4)),width=2*w.mean(),pair_mse=mse(v,z['t']),oracle_mse=mse(v,z['var']),floor_frac=(v<=1.00001e-7).mean()))
            if name!='SELECT_SCORE':save[k+'_halfwidth']=w;save[k+'_var']=v
        np.savez_compressed(dest/(role+'_interval.npz'),**save)
    pd.DataFrame(rows).to_csv(dest/'interval_metrics.csv',index=False)
def summarize():
    verify();z=pd.concat([pd.read_csv(pf(i,e)/'interval_metrics.csv') for i in NEW for e in ENV],ignore_index=True)
    z.to_csv(D/'metrics.csv',index=False);z['noise']=z.env.str[:3]
    z.groupby(['noise','role','arm'])[list(('interval_score','coverage','worst','width','pair_mse','oracle_mse','floor_frac'))].mean().reset_index().to_csv(D/'summary.csv',index=False)
    z[z.role.eq('test')&z.arm.eq('SELECT_SCORE')].groupby(['noise','chosen']).size().rename('count').reset_index().to_csv(D/'selection_counts.csv',index=False)
    tab=z[z.role.eq('test')].groupby(['rep','arm']).interval_score.mean().unstack();rows=[]
    for a,b in SP['registered_secondary_comparisons']:
        delta=(tab[b]-tab[a]).to_numpy();lo,hi=ci([delta],rng('postrep',a));rows.append(dict(method=a,ref=b,score=tab[a].mean(),refscore=tab[b].mean(),
            benefit=delta.mean(),relative_pct=100*delta.mean()/tab[b].mean(),low=lo,high=hi,p=exact(delta),wins=(delta>0).sum()))
    ef=pd.DataFrame(rows);ef['holm_within_2']=correction(ef.p.to_numpy());ef.to_csv(D/'contrasts2.csv',index=False)
    checks=0;maxerr=0.
    for (i,e,r),items in z.groupby(['rep','env','role']):
        with np.load(pf(i,e)/(r+'_interval.npz')) as arr:
            y=arr['y'];p=arr['point']
            for t in items.itertuples():
                w=arr[t.chosen+'_halfwidth'];below=(p-w-y).clip(0);above=(y-p-w).clip(0)
                independent=(2*w+20*(below+above)).mean();maxerr=max(maxerr,abs(independent-t.interval_score))
                assert abs(independent-t.interval_score)<1e-9;checks+=1
    for p,h in json.loads((D/'release.json').read_text())['files'].items():assert sha((ROOT/p).read_bytes())==h
    jj(D/'audit.json',dict(records=checks,max_interval_score_difference=maxerr,n_seeds=len(NEW),n_frozen_blocks=len(NEW)*len(ENV)))
if __name__=='__main__':
    import sys
    command=sys.argv[1];verify();setup()
    if command=='fit':
        for i in NEW:
            if not (OUT/f's{i:02d}'/'base.pkl').exists():base(i)
    with ProcessPoolExecutor(6) as ex:
        fs=[ex.submit(fit if command=='fit' else evaluate,i,e) for i in NEW for e in ENV]
        for j,f in enumerate(as_completed(fs),1):
            f.result()
            if j%16==0:print(command,j,flush=True)
    if command=='fit':release()
    else:summarize()
