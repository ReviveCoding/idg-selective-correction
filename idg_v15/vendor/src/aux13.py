"""Variance controls, bounded residual capacity and fixed-capacity routing."""
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.ensemble import GradientBoostingRegressor
from core13 import *
from stack13 import setup, init, nn, predict

def feat(z,path,kind,role,d):
    u,down,v=path
    extra=np.column_stack((u,down,np.minimum(u,down)))
    if kind=='XQV':extra=np.zeros_like(extra)
    if kind in ('SHUFFLED','CONDITIONAL'):
        ix=permutation((d.ds,role,'v-permutation'),(z['q'],v),kind=='CONDITIONAL');extra=extra[ix]
    return np.column_stack((z['x'],z['q'],v,extra))
def ft(a):return torch.as_tensor(a,dtype=torch.float32)
def vforward(par,x):
    w,b,w2,b2=par
    return F.softplus(F.linear(torch.tanh(F.linear(x,w,b)),w2,b2).flatten())+1.e-6
def vpred(p,X):
    with torch.no_grad():return vforward(nn.unpack(p),ft(X)).numpy().astype(float)
def vfit(A,t,B,b,d):
    p=init(d.ms,'variance');X,Y=ft(A),ft(t);val=mse(vpred(nn.packed(p),B),b)
    best=nn.packed(p);step=0
    for j,ix in enumerate(d.schedule('varFit','var-head',300),1):
        grad=torch.autograd.grad((vforward(p,X[ix])-Y[ix]).square().mean(),p)
        p=tuple((a-.01*g).detach().requires_grad_() for a,g in zip(p,grad))
        if j%50==0:
            vs=mse(vpred(nn.packed(p),B),b)
            if vs<val:val,best,step=vs,nn.packed(p),j
    return best,step
def spline(x):return np.column_stack([x,x**2,x**3]+[np.maximum(x-k,0.)**3 for k in [-.5,0.,.5]])
def ridge(X,y,penalty):
    center=X.mean(axis=0);ss=np.maximum(X.std(axis=0),1.e-7);a=(X-center)/ss
    w=np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return center,ss,w,float(y.mean())
def rp(par,M):
    m,s,w,b=par;return (M-m)/s@w+b
def var_out(model,z,path,role,d):
    pred={'CONST':np.repeat(model['const'],len(z['q'])),
          'SPLINE_X':np.maximum(rp(model['spline'],spline(z['x'])),1.e-7)}
    for k,(p,scale,_) in model['readouts'].items():
        v=vpred(p,feat(z,path,k,role,d));pred['RAW_'+k]=v;pred['CAL_'+k]=np.maximum(scale*v,1.e-7)
    return pred
def cdesign(X,operator):
    m,s,W,b=operator;a=(X-m)/s
    return np.column_stack((a,np.tanh(a@W+b)))
def cn_out(par,x,v):
    return nn.corr_predict(nn.unpack(par),x,v)
def c_legacy(d,az,ap,bz,bp):
    p=init(d.ms,'C');x,v,y=ft(az['x']),ft(ap[2]),ft(az['y'])
    val=mse(bp[2],bz['y']);best=nn.packed(p);step=0
    for j,ix in enumerate(d.schedule('cFit','c-head',300),1):
        delta=.1*torch.tanh(nn.raw(p,x[ix],v[ix]))
        grad=torch.autograd.grad((delta-(y[ix]-v[ix])).square().mean(),p)
        p=tuple((a-.01*g).detach().requires_grad_() for a,g in zip(p,grad))
        if j%50==0:
            vs=mse(bp[2]+cn_out(nn.packed(p),bz['x'],bp[2]),bz['y'])
            if vs<val:best,val,step=nn.packed(p),vs,j
    return best,step
def correct(model,z,path,role,d):
    v=path[2];ans={'NONE':np.zeros(len(v)),'LEGACY_010':cn_out(model['legacy'],z['x'],v)}
    for name,(kind,op,par,cap,gam) in model['new'].items():
        if kind=='offset':delta=np.repeat(par,len(v))
        elif kind=='linear':delta=rp(par,feat(z,path,'XQV',role,d))
        else:delta=rp(par,cdesign(feat(z,path,kind,role,d),op))
        ans[name]=np.clip(delta,-cap,cap)*gam
    return ans
def route_x(z,path,pvar):
    u,down,v=path
    return np.column_stack((z['x'],z['q'],v,u,down,np.minimum(u,down),pvar))
def fit(i,e):
    setup();ts=time.perf_counter();d=Data(i,e);out=pf(i,e);state=get(out/'ALT.pkl')
    cache={}
    def role(s):
        if s not in cache:
            z=d.make(s);cache[s]=z,predict(state,z['x'],z['q'])
        return cache[s]
    a,ap=role('varFit');b,bp=role('varSelect');sc,sp=role('scale')
    vmodel=dict(const=float(a['t'].mean()),spline=ridge(spline(a['x']),a['t'],15.),readouts={})
    for k in ['XQV','PATH','SHUFFLED','CONDITIONAL']:
        par,step=vfit(feat(a,ap,k,'varFit',d),a['t'],feat(b,bp,k,'varSelect',d),b['t'],d)
        coef=sc['t'].mean()/vpred(par,feat(sc,sp,k,'scale',d)).mean()
        vmodel['readouts'][k]=(par,coef,step)
    inter,ip=role('interval');iv=var_out(vmodel,inter,ip,'interval',d)
    vmodel['q90']={}
    for name,variance in iv.items():
        scores=np.abs(inter['y']-ip[2])/np.sqrt(variance)
        k=min(len(scores)-1,int(np.ceil((len(scores)+1)*.90))-1)
        vmodel['q90'][name]=float(np.partition(scores,k)[k])
    vt=time.perf_counter()
    a,ap=role('cFit');b,bp=role('cSelect');yr=a['y']-ap[2]
    legacy,j=c_legacy(d,a,ap,b,bp);cm=dict(legacy=legacy,step=j,new={})
    rr=rng(d.ms,'random-features');W=rr.normal(size=(13,40))/np.sqrt(13);bias=rr.normal(0,.4,40)
    for name,kind,cap in [('OFFSET_010','offset',.1),('LINEAR_010','linear',.1),
          ('RIDGE_XQV_010','XQV',.1),('RIDGE_PATH_010','PATH',.1),('RIDGE_XQV_030','XQV',.3),('RIDGE_PATH_030','PATH',.3)]:
        op=None
        if kind=='offset':par=float(yr.mean());delta=np.repeat(par,len(bp[2]))
        elif kind=='linear':
            par=ridge(feat(a,ap,'XQV','cFit',d),yr,10.);delta=rp(par,feat(b,bp,'XQV','cSelect',d))
        else:
            A=feat(a,ap,kind,'cFit',d);B=feat(b,bp,kind,'cSelect',d)
            op=(A.mean(0),np.maximum(A.std(0),1.e-7),W,bias)
            par=ridge(cdesign(A,op),yr,10.);delta=rp(par,cdesign(B,op))
        delta=np.clip(delta,-cap,cap)
        gam=min([0.,.25,.5,.75,1.],key=lambda g:mse(bp[2]+g*delta,b['y']))
        cm['new'][name]=(kind,op,par,cap,gam)
    ct=time.perf_counter()
    g,gp=role('gain');light=gp[2];heavy=light+correct(cm,g,gp,'gain',d)['RIDGE_PATH_030']
    pvar=var_out(vmodel,g,gp,'gain',d)['CAL_PATH'];reward=(g['y']-light)**2-(g['y']-heavy)**2
    gain=GradientBoostingRegressor(random_state=d.ms,n_estimators=64,max_depth=2,min_samples_leaf=32,learning_rate=.05).fit(route_x(g,gp,pvar),reward)
    pk(out/'aux.pkl',(vmodel,cm,gain));jj(out/'aux.json',dict(variance_seconds=vt-ts,correction_seconds=ct-vt,routing_seconds=time.perf_counter()-ct,
       scale={k:float(x[1]) for k,x in vmodel['readouts'].items()},var_steps={k:x[2] for k,x in vmodel['readouts'].items()},
       C_gamma={k:x[-1] for k,x in cm['new'].items()},legacy_step=j,interval_q90=vmodel['q90']))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor,as_completed
    setup()
    with ProcessPoolExecutor(7) as ex:
        fs=[ex.submit(fit,i,e) for i in range(SPEC['replicates']) for e in ENV]
        for j,f in enumerate(as_completed(fs),1):
            f.result()
            if j%8==0:print(j,flush=True)
