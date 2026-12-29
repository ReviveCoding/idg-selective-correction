"""Prospective paired tests, familywise Holm and independent raw-prediction scoring."""
import itertools,json
import numpy as np
import pandas as pd
from core13 import *
AN=OUT/'analysis'
def exact(a):
    if np.all(a==0):return 1.
    ids=np.arange(1<<len(a),dtype=np.uint32)
    signs=2*((ids[:,None]>>np.arange(len(a)))&1).astype(float)-1
    o=abs(a.mean());return float((np.abs(signs@a/len(a))>=o-1e-14*max(1,o)).mean())
def external_p(groups,gen):
    a=np.concatenate([g/(len(groups)*len(g)) for g in groups]);obs=abs(a.sum())
    if np.all(a==0):return 1.
    hits=0;left=65535
    while left:
        n=min(512,left);signs=(2*gen.integers(0,2,(n,len(a)),dtype=np.int8)-1)
        hits+=int(np.count_nonzero(np.abs(signs@a)>=obs-1e-14*max(1,obs)));left-=n
    return (hits+1)/65536.
def ci(groups,gen):
    out=np.zeros(5000)
    for a in groups:
        out+=a[gen.integers(0,len(a),(5000,len(a)))].mean(1)/len(groups)
    return np.quantile(out,[.025,.975])
def correction(p):
    idx=np.argsort(p,kind='stable');vals=np.asarray(p)[idx]*(len(idx)-np.arange(len(idx)))
    out=np.empty(len(idx));out[idx]=np.minimum(1,np.maximum.accumulate(vals));return out
def analysis():
    AN.mkdir(exist_ok=True)
    raw=pd.concat([pd.read_csv(pf(i,e)/'metrics.csv') for i in range(SPEC['replicates']) for e in ENV],ignore_index=True)
    raw.to_csv(AN/'synthetic_metrics.csv',index=False)
    numeric=[k for k in raw if k not in ['rep','env','role','suite','arm']]
    raw.groupby(['role','suite','arm','env'])[numeric].mean().reset_index().to_csv(AN/'environment_means.csv',index=False)
    raw.groupby(['role','suite','arm'])[numeric].mean().reset_index().to_csv(AN/'pooled_means.csv',index=False)
    r=pd.read_csv(OUT/'rul/scored_engines.csv');r=r[r.train==r.test]
    l=pd.read_csv(OUT/'vision/drive_metrics.csv')
    effects=[];units=[];wp=[]
    for cid,suite,arm,ref,measure in SPEC['primary']:
        if suite in 'VKCTB':
            sub=raw[(raw.role=='test')&(raw.suite==suite)].pivot(index=['rep','env'],columns='arm',values='mse')
            a=sub[[arm,ref]].groupby('rep').mean();g=[(a[ref]-a[arm]).to_numpy()]
            unit_id=list(a.index);stratas=['pooled']*len(a);scores=[a[arm].mean(),a[ref].mean()]
            for env in ENV:
                z=sub.xs(env,level='env');d=z[ref]-z[arm];wp.append(dict(id=cid,env=env,method=z[arm].mean(),reference=z[ref].mean(),
                    benefit=d.mean(),replicate_wins=(d>0).sum(),n=len(d)))
        elif suite=='R':
            g=[];arr=[];unit_id=[];stratas=[]
            for dom,z in r.groupby('test'):
                a=(z[arm]-z.y)**2;b=(z[ref]-z.y)**2;g.append((b-a).to_numpy());arr.append([a.mean(),b.mean()])
                unit_id+=list(z.unit);stratas+=[dom]*len(z)
            scores=np.mean(arr,axis=0)
        else:
            tab=l.pivot(index='drive',columns='method',values='iou');g=[(tab[arm]-tab[ref]).to_numpy()]
            unit_id=tab.index.tolist();stratas=['drive']*len(tab);scores=[tab[arm].mean(),tab[ref].mean()]
        delta=np.mean([x.mean() for x in g]);low,high=ci(g,rng('bootstrap',cid))
        p=exact(g[0]) if suite in 'VKCTB' else external_p(g,rng('sign-flip',cid))
        flat=np.concatenate(g)
        units+=list(dict(id=cid,stratum=t,unit=u,benefit=v) for t,u,v in zip(stratas,unit_id,flat))
        effects.append(dict(id=cid,suite=suite,method=arm,reference=ref,measure=measure,
            method_score=scores[0],reference_score=scores[1],benefit=delta,relative_pct=100*delta/scores[1],
            low=low,high=high,p=p,n=len(flat),wins=int((flat>0).sum()),ties=int((flat==0).sum())))
    ef=pd.DataFrame(effects);ef['holm']=correction(ef.p.to_numpy());ef.to_csv(AN/'primary_17.csv',index=False)
    pd.DataFrame(units).to_csv(AN/'primary_units.csv',index=False);pd.DataFrame(wp).to_csv(AN/'by_environment_primary.csv',index=False)
    krows=[]
    for i in range(SPEC['replicates']):
        for env in ENV:
            for method in SPEC['K']['arms']:
                s=json.loads((pf(i,env)/(method+'.json')).read_text());krows.append(dict(rep=i,env=env,method=method,work=s['work'],budget=s['budget'],k1=s['K']['1'],k3=s['K']['3'],
                  steps=s['steps'],selected=s['selected'],seconds=s['seconds']))
    pd.DataFrame(krows).to_csv(AN/'compute.csv',index=False)
def audit():
    from vision13 import load_inputs,read_labels,match,pair_metrics,BOX
    tally=0;maxdiff=0.;vals=0;tests=0;effects=pd.read_csv(AN/'primary_17.csv')
    for i in range(SPEC['replicates']):
        for e in ENV:
            df=pd.read_csv(pf(i,e)/'metrics.csv')
            for r in TEST:
                with np.load(pf(i,e)/(r+'.npz')) as z:
                    for row in df.loc[df.role.eq(r)].itertuples():
                        arr=z[row.suite+'_'+row.arm];y=z['t' if row.suite=='V' else 'y']
                        delta=abs(float(np.dot(arr-y,arr-y)/len(arr))-row.mse)
                        maxdiff=max(delta,maxdiff);assert delta<4e-12
                        if row.suite=='B' and row.arm.endswith('20'):assert z['mask_'+row.arm].sum()==len(arr)//5
                        tally+=1;vals+=len(y)
            tests+=1
    rr=pd.read_csv(OUT/'rul/scored_engines.csv');rm=pd.read_csv(OUT/'rul/domain_metrics.csv');eng_checks=0
    for row in rm.itertuples():
        tab=rr[(rr.train==row.train)&(rr.test==row.test)]
        truth=np.loadtxt(ROOT/'input/cmapss'/('RUL_'+row.test+'.txt'))
        assert np.array_equal(tab.y,truth) and abs(np.sqrt(np.mean((tab[row.method]-truth)**2))-row.rmse)<1e-10;eng_checks+=1
    p=pd.read_csv(OUT/'vision/test_predictions.csv.gz',dtype={'image':str,'drive':str});g=p.loc[p.gt_index>=0]
    vd=pd.read_csv(OUT/'vision/drive_metrics.csv');gt=g[['gt_'+k for k in BOX]].to_numpy()
    vi=0
    imgs,alltab,groups=load_inputs();tab=alltab[alltab.role.eq('test')].reset_index(drop=True)
    assert tab.image.tolist()==p.image.tolist() and np.array_equal(tab.anchor,p.anchor)
    lab=read_labels(imgs,'test');ncar=sum(len(labs.get('Car',[])) for labs in lab.values());ap=pd.read_csv(OUT/'vision/detection_metrics.csv');dc=0
    for m in SPEC['L']['arms']:
        cs=[m+'_'+k for k in BOX];a=g[cs].to_numpy();left=np.maximum(a[:,:2],gt[:,:2]);right=np.minimum(a[:,2:],gt[:,2:])
        inter=np.maximum(0,right-left).prod(1);iou=inter/((a[:,2:]-a[:,:2]).prod(1)+(gt[:,2:]-gt[:,:2]).prod(1)-inter)
        av=pd.Series(iou,index=g.drive).groupby(level=0).mean();old=vd[vd.method==m].set_index('drive')
        assert np.abs(av-old.iou).max()<1e-8;vi+=len(av)
        for thr in [.5,.7]:
            assignment,_,ignored=match(tab,lab,p[cs].to_numpy(),thr,True)
            z=ap[(ap.method==m)&(ap.threshold==thr)].iloc[0];nt=(assignment>=0).sum();nf=((assignment<0)&(~ignored)).sum()
            assert nt==z.TP and nf==z.FP and z.GT==ncar and ncar-nt==z.FN;dc+=1
    rawp=effects.p.to_numpy();m=len(rawp)
    independent=np.array([min(1.,max(p*(m-np.sum(rawp<p)) for p in rawp if p<=cutoff)) for cutoff in rawp])
    assert np.allclose(independent,effects.holm,atol=5e-14,rtol=0)
    uu=pd.read_csv(AN/'primary_units.csv')
    for row in effects.itertuples():
        subset=uu[uu.id==row.id];assert abs(subset.groupby('stratum').benefit.mean().mean()-row.benefit)<1e-9
        if row.suite in 'VKCTB':
            a=subset.benefit.to_numpy();num=len(a)
            s=np.fromiter((abs(np.dot(signs,a))>=abs(a.sum())-num*1.e-14 for signs in itertools.product([-1,1],repeat=num)),int)
            assert abs(s.mean()-row.p)<1e-12
    extra=OUT/'bias_supplement'
    br=pd.read_csv(extra/'metrics.csv');bsc=0;cfg=json.loads((SRC/'bias_supplement.json').read_text())
    for (i,prof),sub in br.groupby(['rep','profile']):
        with np.load(extra/f's{i:02d}'/(prof+'.npz')) as arrays:
            for row in sub.itertuples():
                assert abs(mse(arrays[row.arm],arrays['y'])-row.mse)<2e-12;bsc+=1
    assert bsc==16*len(cfg['profiles'])*len(cfg['arms'])
    for j in range(SPEC['replicates']):
        for env in ENV:
            kbase=pf(j,env)
            summaries={m:json.loads((kbase/(m+'.json')).read_text()) for m in SPEC['K']['arms']}
            a=summaries['VALUE'];b=summaries['PERMUTED']
            assert a['K']==b['K'] and a['work']==b['work'] and all(len(bl['high'])==2 for bl in a['blocks']+b['blocks'])
            for m,v in summaries.items():assert v['work']<=v['budget'] and len(v['trace'])==8
    lock=json.loads((OUT/'release.json').read_text())
    for path,h in lock['files'].items():assert sha((ROOT/path).read_bytes())==h,path
    jj(AN/'audit.json',dict(model_and_training_hashes=len(lock['files']),synthetic_blocks=tests,metric_rows=tally,method_row_predictions=vals,max_loss_error=maxdiff,
            rul_domain_method_checks=eng_checks,vision_drive_method_checks=vi,vision_detection_checks=dc,holm_checks=len(effects),synthetic_exact_recomputed=13,bias_supplement_raw_losses=bsc,matched_cost_pairs=64))
if __name__=='__main__':analysis();audit()
