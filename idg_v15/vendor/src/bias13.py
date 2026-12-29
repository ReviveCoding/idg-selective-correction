"""Secondary sign-pattern and net-range replication, frozen before test scoring."""
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import torch
from core13 import *
from stack13 import setup,init,nn,tensors,slice_t,pack,unpack
S=json.loads((SRC/'bias_supplement.json').read_text())
def verify():
    assert sha((SRC/'bias_supplement.json').read_bytes())==json.loads((ROOT/'bias_seal.json').read_text())['sha256']
def shifted(z,profile):
    term=.5*np.tanh(3*z['x'][:,0]) if profile.startswith('SPATIAL') else .5*np.sqrt(1-np.tanh(3)/3)
    return dict(z,q=z['q']+(term if profile.endswith('PLUS') else -term))
def forward(k,th,ph,x,q):
    lo,hi=(0,1) if k=='ID_ROLE' else ((-.5,.5) if k=='SIGNED_CAP_ROLE' else (-1,1))
    u=nn.raw(th,x,q).clamp(lo,hi);U=q+u;down=nn.raw(ph,x,U).clamp(lo,hi);return u,U,down,U-down
def both(k,th,ph,t):
    x,q,y=t;u,U,down,V=forward(k,th,ph,x,q);legacy='N_REF_MATCH' if k=='SIGNED_TASK' else 'N_ALT'
    return nn.loss_terms(legacy,y,u,U,down,V)
def update(p,loss):
    grad=torch.autograd.grad(loss.mean(),p);return tuple((v-.01*g).detach().requires_grad_() for v,g in zip(p,grad))
def fit(i,pr):
    verify();setup();d=Data(i,'SYM0');ak,bk,sk=[shifted(d.make(r),pr) for r in ('inner','outer','select')]
    a,b,s=map(tensors,(ak,bk,sk));A=d.schedule('inner','neural',1200);B=d.schedule('outer','neural',400)
    models={};info={};dest=OUT/'bias_supplement'/f's{i:02d}';ts=time.perf_counter()
    for k in S['arms']:
        th,ph=init(d.ms,'I'),init(d.ms,'D');best=None;score=float('inf');top=0
        for t in range(400):
            td=tuple(v.detach() for v in th)
            for ix in A[3*t:3*t+3]:ph=update(ph,both(k,td,ph,slice_t(a,ix))[1])
            th=update(th,both(k,th,tuple(v.detach() for v in ph),slice_t(b,B[t]))[0])
            if (t+1)%50==0:
                with torch.no_grad():out=forward(k,th,ph,s[0],s[1])[-1].numpy()
                loss=mse(out,sk['y'])
                if loss<score:score,best,top=loss,pack((th,ph)),t+1
        models[k]=best;info[k]=dict(MSE_select=score,step=top)
    pk(dest/(pr+'.pkl'),models);jj(dest/(pr+'.json'),dict(selection=info,seconds=time.perf_counter()-ts))
def evaluate():
    verify();setup();assert (OUT/'release.json').exists();rows=[]
    for i in range(SPEC['replicates']):
        d=Data(i,'SYM0');z=d.make('test',True);dest=OUT/'bias_supplement'/f's{i:02d}'
        for pr in S['profiles']:
            zz=shifted(z,pr);x,q,y=tensors(zz);states=get(dest/(pr+'.pkl'));saved={'y':z['y'],'q':zz['q']}
            for k,p in states.items():
                with torch.no_grad():a=forward(k,*unpack(p),x,q)[-1].numpy().astype(float)
                rows.append(dict(rep=i,profile=pr,arm=k,mse=mse(a,z['y']),mean_function_mse=mse(a,z['f'])));saved[k]=a
            np.savez_compressed(dest/(pr+'.npz'),**saved)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'bias_supplement'/'metrics.csv',index=False)
    res=[]
    for pr,t in frame.groupby('profile'):
        z=t.pivot(index='rep',columns='arm',values='mse')
        for k in ['SIGNED_TASK','SIGNED_ROLE','SIGNED_CAP_ROLE']:
            arr=(z[k]-z.ID_ROLE).to_numpy();gen=rng('bias-supplement-ci',pr,k);boot=arr[gen.integers(0,16,(5000,16))].mean(1)
            lo,hi=np.quantile(boot,[.025,.975]);res.append(dict(profile=pr,reference=k,ID_MSE=z.ID_ROLE.mean(),ref_MSE=z[k].mean(),benefit=arr.mean(),relative_pct=100*arr.mean()/z[k].mean(),low=lo,high=hi,wins=(arr>0).sum()))
    pd.DataFrame(res).to_csv(OUT/'bias_supplement'/'summary.csv',index=False)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='fit':
        setup()
        with ProcessPoolExecutor(8) as ex:
            fs=[ex.submit(fit,i,pr) for i in range(SPEC['replicates']) for pr in S['profiles']]
            for j,f in enumerate(as_completed(fs),1):
                f.result()
                if j%8==0:print(j,flush=True)
    else:evaluate()
