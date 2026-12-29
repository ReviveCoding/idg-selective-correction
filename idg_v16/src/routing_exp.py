"""Frozen stack, fresh input/label draws, source-selected single candidate, shared cheap gain and adaptive second look."""
from pathlib import Path
import pickle, os, hashlib, json
import numpy as np,pandas as pd,torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import policies as p
from core13 import Data, get, pf, rng,ENV
from stack13 import unpack,nn,setup
from aux13 import ft
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'out'/'routing';O.mkdir(parents=True,exist_ok=True)
RATES=(0,.1,.2,.4,1)
ARMS=('LIGHT','HEAVY','OLD_GAIN','VALID_SINGLE','FIXED_TWO','CONT_TWO','SHARED','CASCADE','VALID_POLICY')
def new(d,role,n):
    r=rng('IDG16-paired-new-input',d.ds,role);x=r.uniform(-1,1,(n,8))
    if role=='COV':x[:,0]=2*np.sqrt((x[:,0]+1)/2)-1
    mean=2*x[:,0]+np.sin(np.pi*x[:,1])+.5*x[:,2]**2+.5*x[:,3]*x[:,4]
    sd=np.full(n,.4) if d.e.startswith('SYM') else .15+.75/(1+np.exp((-3 if role!='NOISE_REVERSE' else 3)*x[:,0]))
    y=(mean+sd*r.standard_normal(n)-d.center)/d.sd
    if role=='OUTLIER':y+=r.binomial(1,.06,n)*r.normal(0,2.5,n)
    return x,y
class Runtime:
    def __init__(self,rep,env):
        self.d=Data(rep,env);self.env=env
        self.st=unpack(get(pf(rep,env)/'ALT.pkl'));self.vm,self.cm,self.old=get(pf(rep,env)/'aux.pkl')
        self.mo=get(p.DEST/f'{rep}_{env}.pkl')
    def light(self,x):
        q=self.d.base.predict(x)-(.5 if self.env.endswith('D') else 0)
        with torch.inference_mode():u,_,h,b,_,_=nn.forward('N_ALT',*self.st,ft(x),ft(q))
        return {'x':x,'q':q},tuple(a.numpy().astype(float) for a in (u,h,b))
    def features(self,z,path):return p.desc(self.d,z,path,self.vm,'v16')[0]
    def correction(self,z,path,j):return p.delta(self.d,z,path,self.cm,j,'v16')
    def values(self,X):
        return np.stack([self.mo['h'][j]['grid'][-1].predict(X) for j in [0,1]],axis=1)
    def cached(self,x):
        z,path=self.light(x);return z,path,self.features(z,path),np.stack([self.correction(z,path,j) for j in [0,1]],1)
def cheap(z,path):
    x=z['x'];q=z['q'];u,h,b=path
    return np.column_stack((x,q,b,u,h,x*x,np.abs(x[:,0]),q*q,q*x[:,0],(b-q)*x[:,0]))
def calc(arm,rt,z,path,X,cfg):
    n=len(z['q']);zero=np.zeros(n,dtype=int);one=np.ones(n)
    if arm=='VALID_POLICY':arm=cfg['winner']
    if arm=='OLD_GAIN':return rt.old.predict(X),one,zero,0
    if arm=='CONT_TWO':
        s,t,k=p.info('MULTI',X,rt.mo);return s,t,k,n
    j=cfg['single'];m=rt.mo['h'];s0=None
    if arm in ('VALID_SINGLE','CASCADE'):s0=m[j]['grid'][-1].predict(X)
    if arm=='VALID_SINGLE':return s0,one,zero+j,0
    if arm=='CASCADE':
        pred=cfg['cheap'].predict(cheap(z,path))[:,-1];idx=np.flatnonzero(pred>=cfg['threshold']);k=zero+j
        if len(idx):
            alt=m[1-j]['grid'][-1].predict(X[idx]);change=alt>s0[idx];s0[idx]=np.maximum(s0[idx],alt);k[idx[change]]=1-j
        return s0,one,k,len(idx)
    s=(cfg['cheap'].predict(cheap(z,path))[:,:2] if arm=='SHARED' else rt.values(X))
    k=s.argmax(1);return s[np.arange(n),k],one,k,(0 if arm=='SHARED' else n)
def fit(rt,i,e):
    z,b,X,D,_=p.features(rt.d,'gain');_,pg=rt.light(z['x'])
    target=np.column_stack((rt.values(X),np.abs(D[:,0]-D[:,1])))
    cheapmodel=make_pipeline(StandardScaler(),Ridge(alpha=30)).fit(cheap(z,pg),target)
    xx,y=new(rt.d,'VALID',4096);z,pa,X,D=rt.cached(xx);base=pa[-1];s=rt.values(X)
    scores=[np.mean((y-(base+p.select(s[:,j],.2)*D[:,j]))**2) for j in [0,1]]
    cfg={'single':int(np.argmin(scores)),'cheap':cheapmodel,'threshold':float(np.quantile(cheapmodel.predict(cheap(z,pa))[:,-1],.65))}
    err={}
    for nm in ['VALID_SINGLE','FIXED_TWO','CONT_TWO','SHARED','CASCADE']:
        sc,tt,kk,_=calc(nm,rt,z,pa,X,cfg);est=base+p.select(sc,.2)*tt*D[np.arange(len(base)),kk];err[nm]=np.mean((y-est)**2)
    cfg['winner']=min(err,key=err.get)
    return cfg

def lazy(rt,x,nm,rate,cfg):
    z,path=rt.light(x);b=path[-1].copy()
    if nm=='LIGHT':return b,0
    if nm=='HEAVY':return b+rt.correction(z,path,0),len(b)
    act_name=cfg['winner'] if nm=='VALID_POLICY' else nm
    X=None if act_name=='SHARED' else rt.features(z,path)
    s,t,k,_=calc(act_name,rt,z,path,X,cfg);sel=p.select(s,rate)
    for j in (0,1):
        ix=np.flatnonzero(sel&(k==j))
        if len(ix):
            zz={a:v[ix] for a,v in z.items()};pp=tuple(v[ix] for v in path)
            b[ix]+=t[ix]*rt.correction(zz,pp,j)
    return b,int(sel.sum())
def run(rep,e):
    rt=Runtime(rep,e);cfg=fit(rt,rep,e);rows=[];strata=[];chk=[]
    with open(O/f'config_{rep}_{e}.pkl','wb') as f:pickle.dump(cfg,f,protocol=5)
    for role in ['IID','COV','NOISE_REVERSE','OUTLIER','HIDDEN_FLIP']:
        xx,y=new(rt.d,'IID' if role=='HIDDEN_FLIP' else role,4096);z,path,X,D=rt.cached(xx);b=path[-1]
        if role=='HIDDEN_FLIP':y=2*b-y
        rec={'y':y.astype('f'),'base':b.astype('f'),'D':D.astype('f')};dis=np.abs(D[:,0]-D[:,1]);bins=np.digitize(dis,np.quantile(dis,[.25,.5,.75]))
        for a in ARMS:
            if a not in ['LIGHT','HEAVY']:s,t,k,second=calc(a,rt,z,path,X,cfg)
            for f in RATES:
                if a in ['LIGHT','HEAVY']:
                    active=np.full(len(b),a=='HEAVY');out=b+(D[:,0] if a=='HEAVY' else 0);second=0
                else:
                    active=p.select(s,f);out=b+active*t*D[np.arange(len(b)),k]
                er=(out-y)**2;rows.append((rep,e,role,a,f,er.mean(),np.abs(out-y).mean(),active.mean(),second/len(b),cfg['single'],cfg['winner']))
                if f==.2 and role=='IID':
                    rec[a]=out.astype('f')
                    for g in range(4):strata.append((rep,e,a,g,np.mean(er[bins==g]),int(sum(bins==g))))
                    if rep==300:
                        for bn in [128,512]:
                            pred,c=lazy(rt,xx[:bn],a,f,cfg);expected=out[:bn]
                            err=np.max(np.abs(pred-expected));chk.append((e,a,bn,err,c));assert err<4e-5
        if role=='IID':np.savez_compressed(O/f'iid_{rep}_{e}.npz',**rec)
    pd.DataFrame(rows,columns=['seed','env','scenario','arm','budget','mse','mae','active_rate','second_score_rate','single','val_winner']).to_csv(O/f'metrics_{rep}_{e}.csv',index=False)
    pd.DataFrame(strata,columns=['seed','env','arm','disagreement_quartile','mse','n']).to_csv(O/f'quartile_{rep}_{e}.csv',index=False)
    if chk:pd.DataFrame(chk,columns=['env','arm','batch','max_error','calls']).to_csv(O/f'lazy_{rep}_{e}.csv',index=False)
if __name__=='__main__':
    setup()
    for i in range(300,316):
        for e in ENV:
            if not (O/f'metrics_{i}_{e}.csv').exists():run(i,e)
        print('finished routing',i,flush=True)
