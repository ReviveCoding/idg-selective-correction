"""Seal frozen models, then score each predeclared method without updating it."""
import argparse, io
import numpy as np
import pandas as pd
from core13 import *
from stack13 import setup,predict
from aux13 import var_out,correct,route_x
from trees13 import outputs

def release():
    design_seal();paths=[]
    for i in range(SPEC['replicates']):
        paths.extend([OUT/f's{i:02d}'/('base.'+s) for s in ('pkl','json')])
        for e in ENV:
            for name in ['ALT',*SPEC['K']['arms'],'aux','trees']:
                paths.extend([pf(i,e)/(name+'.'+s) for s in ('pkl','json')])
    for dom in ['FD001','FD002','FD003','FD004']:
        paths.extend([OUT/'rul'/(dom+'.'+s) for s in ('pkl','json')])
    paths.extend([OUT/'vision'/'models.pkl',OUT/'vision'/'fit.json'])
    paths.extend(sorted((OUT/'rul').glob('FD*_FD*.csv')))
    assert len(list((OUT/'rul').glob('FD*_FD*.csv')))==6
    bias=json.loads((SRC/'bias_supplement.json').read_text());assert sha((SRC/'bias_supplement.json').read_bytes())==json.loads((ROOT/'bias_seal.json').read_text())['sha256']
    paths.extend(OUT/'bias_supplement'/f's{i:02d}'/(name+'.'+suffix) for i in range(SPEC['replicates']) for name in bias['profiles'] for suffix in ('pkl','json'))
    assert not (OUT/'release.json').exists()
    dig={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in paths}
    src={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in sorted((ROOT/'src').rglob('*.py'))}
    jj(OUT/'release.json',dict(files=dig,source=src,sealed=time.time(),protocol=sha((SRC/'protocol.json').read_bytes())))
def point(y,f,p):
    return dict(mse=mse(y,p),mae=np.abs(y-p).mean(),mean_function_mse=mse(f,p),bias=(p-f).mean())
def balanced_scores(r):
    return np.quantile(r,[.1,.5,.9]).tolist()
def evaluate_block(i,e):
    setup();ts=time.perf_counter();d=Data(i,e);out=pf(i,e);alt=get(out/'ALT.pkl');vm,cm,router=get(out/'aux.pkl');trees=get(out/'trees.pkl')
    metrics=[];timing={}
    for role in TEST:
        z=d.make(role,evaluate=True);q=z['q'];x=z['x'];y=z['y'];p=predict(alt,x,q);v=p[2]
        bank={k:np.asarray(z[k],dtype=np.float64) for k in ['y','f','var','t','q']};bank['x1']=x[:,0];bank['ALT']=v
        var=var_out(vm,z,p,role,d);bins=np.digitize(x[:,0],[-.5,0,.5])
        for k,arr in var.items():
            lo=vm['q90'][k]*np.sqrt(arr);hit=np.abs(y-v)<=lo;er=arr-z['var'];cov=[hit[bins==j].mean() for j in range(4)]
            metrics.append(dict(suite='V',arm=k,role=role,mse=mse(z['t'],arr),oracle_mse=np.mean(er**2),
                mean_bias=er.mean(),centered_mse=er.var(),mean_pred=arr.mean(),mean_target=z['var'].mean(),coverage=hit.mean(),
                worst_coverage=min(cov),width=(2*lo).mean(),**{f'coverage_bin{j}':val for j,val in enumerate(cov)}))
            bank['V_'+k]=arr
        if role=='test':
            for k in SPEC['K']['arms']:
                pred=predict(get(out/(k+'.pkl')),x,q)[2];bank['K_'+k]=pred
                metrics.append(dict(suite='K',arm=k,role=role,**point(y,z['f'],pred)))
            for k,pred in outputs(trees,z).items():
                bank['T_'+k]=pred;metrics.append(dict(suite='T',arm=k,role=role,**point(y,z['f'],pred)))
            cs=correct(cm,z,p,role,d)
            for k,delta in cs.items():
                pred=v+delta;bank['C_'+k]=pred
                cap=.3 if k.endswith('030') else .1
                metrics.append(dict(suite='C',arm=k,role=role,abs_move=np.abs(delta).mean(),at90=(np.abs(delta)>=.9*cap).mean(),**point(y,z['f'],pred)))
            t0=time.perf_counter();scr=router.predict(route_x(z,p,var['CAL_PATH']));timing['routing_score_seconds']=time.perf_counter()-t0
            heavy=v+cs['RIDGE_PATH_030'];gain_obs=(y-v)**2-(y-heavy)**2
            ranks={'RANDOM20':rng(d.ds,'route-test').random(len(q)), 'VAR20':var['CAL_PATH'],'DISAGREE20':np.abs(v-heavy),'GAIN20':scr,'ORACLE20':gain_obs}
            for k in SPEC['B']['arms']:
                mask=(np.zeros(len(y),bool) if k=='LIGHT' else np.ones(len(y),bool) if k=='HEAVY' else capacity(ranks[k]))
                if k.endswith('20'):assert mask.sum()==int(.2*len(y))
                pred=np.where(mask,heavy,v);bank['B_'+k]=pred;bank['mask_'+k]=mask
                metrics.append(dict(suite='B',arm=k,role=role,count_routed=mask.sum(),
                      gain_selected=float(gain_obs[mask].mean()) if np.any(mask) else None,**point(y,z['f'],pred)))
        np.savez_compressed(out/(role+'.npz'),**bank)
    df=pd.DataFrame(metrics);df.insert(0,'env',e);df.insert(0,'rep',i);df.to_csv(out/'metrics.csv',index=False)
    jj(out/'scoring.json',dict(seconds=time.perf_counter()-ts,**timing))
def eval_rul():
    assert (OUT/'release.json').is_file();dest=OUT/'rul';rows=[];preds=[]
    for path in sorted(dest.glob('FD*_FD*.csv')):
        train,test=path.stem.split('_');frame=pd.read_csv(path)
        y=np.loadtxt(ROOT/'input'/'cmapss'/('RUL_'+test+'.txt'))
        assert frame.unit.tolist()==list(range(1,len(y)+1))
        frame.insert(0,'test',test);frame.insert(0,'train',train);frame.insert(3,'y',y);preds.append(frame)
        for arm in SPEC['R']['arms']:
            p=frame[arm].to_numpy();er=p-y
            rows.append(dict(train=train,test=test,method=arm,n=len(y),mse=mse(y,p),rmse=np.sqrt(mse(y,p)),
                 mae=np.abs(er).mean(),bias=er.mean(),late_rate=(er>0).mean()))
    pd.concat(preds).to_csv(dest/'scored_engines.csv',index=False,float_format='%.17g')
    pd.DataFrame(rows).to_csv(dest/'domain_metrics.csv',index=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['release','run']);mode=parser.parse_args().mode
    if mode=='release':release()
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        assert (OUT/'release.json').exists();setup();eval_rul()
        with ProcessPoolExecutor(6) as ex:
            fs=[ex.submit(evaluate_block,i,e) for i in range(SPEC['replicates']) for e in ENV]
            for j,f in enumerate(as_completed(fs),1):
                f.result()
                if j%8==0:print(j,flush=True)
