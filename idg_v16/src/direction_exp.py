"""Same-capacity directional hypotheses on entirely new data and model seeds."""
import hashlib, os, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from stack13 import init, nn, setup, pack, unpack
from bias13 import update
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'out'/'direction'
MODES=('SIGNED','UP_DOWN','DOWN_UP','DIRECT_PARALLEL','UP_NO_ROLE','UP_SHUFFLE','DIRECT_ONE')
PROFILES=('NONE','SPATIAL_PLUS','SPATIAL_MINUS','CONST_PLUS','CONST_MINUS','MIX','NEG_HEAVY')
def gen(*keys):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(str(keys).encode()).digest()[:8],'little'))
def raw(i,role,n):
    r=gen('16-direction',i,role);x=r.uniform(-1,1,(n,8))
    f=2*x[:,0]+np.sin(np.pi*x[:,1])+.5*x[:,2]**2+.5*x[:,3]*x[:,4]
    return x,f+r.normal(0,.4,n)
def net(mode,th,ph,x,q,perm=None):
    if mode=='DIRECT_ONE':
        delta=nn.raw(th,x,q).clamp(-1,1)
        return delta,q+delta,delta,q+delta
    orient=-1 if mode=='DOWN_UP' else 1
    cap=(-.5,.5) if mode in ['SIGNED','DIRECT_PARALLEL'] else (0.,1.)
    u=nn.raw(th,x,q).clamp(*cap);first=q+orient*u
    mid=(q if mode=='DIRECT_PARALLEL' else (q+orient*u[perm] if mode=='UP_SHUFFLE' else first))
    down=nn.raw(ph,x,mid).clamp(*cap)
    return u,first,down,first-orient*down
def permute(q,seed):
    a=np.arange(len(q));bins=np.digitize(q.detach().numpy(),np.quantile(q.detach().numpy(),[.25,.5,.75]));r=gen('shuffle',seed)
    for b in np.unique(bins):
        j=np.where(bins==b)[0];a[j]=r.permutation(j)
    return torch.from_numpy(a)
def loss(mode,th,ph,v,step):
    x,q,y=v;idx=permute(q,step) if mode=='UP_SHUFFLE' else None
    u,U,h,V=net(mode,th,ph,x,q,idx);sg=-1 if mode=='DOWN_UP' else 1
    if mode=='DIRECT_ONE':
        l=(V-y).square()+.005*u.square()
        return l,l
    ei=sg*(U-y);ed=sg*(V-y)
    ri=.1*torch.where(ei<0,.8,.2)*ei.square();rd=.1*torch.where(ed<0,.2,.8)*ed.square()
    if mode=='UP_NO_ROLE':ri=rd=0.
    return (V-y).square()+.005*u.square()+ri,(V-y).square()+.005*h.square()+rd
def single_init(i):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(i); layers=[torch.nn.Linear(9,48),torch.nn.Linear(48,48),torch.nn.Linear(48,1)]
        with torch.no_grad():layers[-1].weight.uniform_(-.001,.001);layers[-1].bias.fill_(.1)
        return tuple(v.detach().clone().requires_grad_(True) for lay in layers for v in lay.parameters())
def work(i):
    setup();OUT.mkdir(parents=True,exist_ok=True)
    xb,yb=raw(i,'base',2048);mu,sd=yb.mean(),yb.std()
    base=GradientBoostingRegressor(n_estimators=64,max_depth=2,min_samples_leaf=16,learning_rate=.05,random_state=i).fit(xb,(yb-mu)/sd)
    def sample(role,n,pr):
        x,y=raw(i,role,n);q=base.predict(x);z=.5*np.tanh(3*x[:,0]);k=.5*np.sqrt(1-np.tanh(3)/3)
        rr=gen('profile',i,role);ss={'NONE':0,'SPATIAL_PLUS':1,'SPATIAL_MINUS':2,'CONST_PLUS':3,'CONST_MINUS':4}
        idx=rr.choice(5,n,p=[.12,.06,.62,.05,.15]) if pr=='NEG_HEAVY' else (rr.integers(0,5,n) if pr=='MIX' else np.full(n,ss[pr]))
        q=q+np.choose(idx,[np.zeros(n),z,-z,np.full(n,k),np.full(n,-k)])
        return tuple(torch.tensor(a,dtype=torch.float32) for a in (x,q,(y-mu)/sd))
    inner,outer,valid,gain=[sample(k,2048,'MIX') for k in ['inner','outer','valid','gain']]
    ri=gen(i,'inner-batches').integers(2048,size=(1200,64));ro=gen(i,'outer-batches').integers(2048,size=(400,64))
    def infer(mode,state,v):
        ii=permute(v[1],419) if mode=='UP_SHUFFLE' else None
        with torch.no_grad():return net(mode,*unpack(state),v[0],v[1],ii)[3].numpy().copy()
    def feats(v):return np.column_stack((v[0].numpy(),v[1].numpy()))
    states={};steps={}
    for mode in MODES:
        th=single_init(i) if mode=='DIRECT_ONE' else init(i,'I');ph=init(i,'D');best=np.inf
        for t in range(400):
            td=tuple(x.detach() for x in th)
            for j in range(3):
                bb=tuple(x[ri[3*t+j]] for x in inner)
                if mode=='DIRECT_ONE':th=update(th,loss(mode,th,ph,bb,3*t+j)[0])
                else:ph=update(ph,loss(mode,td,ph,bb,3*t+j)[1])
            bb=tuple(x[ro[t]] for x in outer);th=update(th,loss(mode,th,tuple(x.detach() for x in ph),bb,t+1400)[0])
            if (t+1)%50==0:
                s=pack((th,ph));l=np.mean((valid[2].numpy()-infer(mode,s,valid))**2)
                if l<best:best=l;states[mode]=s;steps[mode]=t+1
    arms=MODES[:3];pv=np.stack([infer(k,states[k],valid) for k in arms],axis=1)
    single=int(np.argmin(np.mean((pv-valid[2].numpy()[:,None])**2,axis=0)))
    pg=np.stack([infer(k,states[k],gain) for k in arms],axis=1);L=(pg-gain[2].numpy()[:,None])**2
    gates=[HistGradientBoostingRegressor(max_iter=48,max_leaf_nodes=7,min_samples_leaf=64,l2_regularization=4,early_stopping=False,random_state=i).fit(feats(gain),L[:,0]-L[:,j]) for j in (1,2)]
    rows=[]; records={}
    for prof in PROFILES:
        v=sample('untouched_test',4096,prof);Y=v[2].numpy();p={k:infer(k,states[k],v) for k in MODES};pp=np.stack([p[k] for k in arms],1);scores=np.column_stack((np.zeros(len(Y)),*[g.predict(feats(v)) for g in gates]))
        p['VALID_SINGLE']=pp[:,single];p['BLIND_GATE2']=pp[np.arange(len(Y)),scores[:,:2].argmax(1)];p['BLIND_GATE3']=pp[np.arange(len(Y)),scores.argmax(1)];p['GBRT']=v[1].numpy()
        p['ORACLE3']=pp[np.arange(len(Y)),((pp-Y[:,None])**2).argmin(1)]
        for name,a in p.items():rows.append(dict(seed=i,profile=prof,arm=name,mse=float(np.mean((a-Y)**2)),mae=float(np.mean(np.abs(a-Y))),n=len(Y),chosen_single=arms[single],steps=steps.get(name,0)))
        records[prof]=np.stack([Y,*p.values()],axis=1)
    np.savez_compressed(OUT/f'pred_{i}.npz',names=['y',*p.keys()],**records);pd.DataFrame(rows).to_csv(OUT/f'metrics_{i}.csv',index=False)
    with open(OUT/f'models_{i}.pkl','wb') as f:pickle.dump((base,mu,sd,states,steps,gates,single),f,protocol=5)
    return i
if __name__=='__main__':
    finite = [i for i in range(600,616) if not (OUT/f'models_{i}.pkl').exists()]
    nworkers=int(os.environ.get('IDG_DIRECTION_WORKERS','1'))
    if nworkers==1:
        for i in finite:print('fitted seed',work(i),flush=True)
    else:
        with ProcessPoolExecutor(nworkers) as pool:
            for i in pool.map(work,finite):print('fitted seed',i,flush=True)
