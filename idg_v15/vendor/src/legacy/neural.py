"""Functional, finite-K CPU SGD. Only STACK differentiates the follower's training."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from common import REPS, arrays, seed, directory, world_of, batch_schedule, mse, putj, dumpp, loadp, arrhash


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def init_heads(ms, correction=False):
    # Group is constant across methods and environments within replicate.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed(ms, 1, "C_init" if correction else "neural_init"))
        results=[]
        for _ in range(1 if correction else 2):
            layers=[torch.nn.Linear(9,32),torch.nn.Linear(32,32),torch.nn.Linear(32,1)]
            with torch.no_grad():
                if correction:
                    layers[-1].weight.zero_()
                else:
                    layers[-1].weight.uniform_(-.001,.001)
                layers[-1].bias.fill_(0. if correction else .1)
            results.append(tuple(p.detach().clone().requires_grad_() for l in layers for p in l.parameters()))
    return results


def flat(parts):
    return torch.cat([v.reshape(-1) for v in parts])


def packed(params):
    return tuple(p.detach().numpy().copy() for p in params)


def unpack(vec, require=True):
    return tuple(torch.from_numpy(p.copy()).requires_grad_(require) for p in vec)


def raw(params,x,q):
    w1,b1,w2,b2,w3,b3=params
    features=torch.cat((x,q[:,None]),dim=1)
    h1=torch.tanh(F.linear(features,w1,b1))
    h2=torch.tanh(F.linear(h1,w2,b2))
    return F.linear(h2,w3,b3).squeeze(-1)


def low_bound(arm):
    return -1. if arm in ("N_REF_MATCH","N_SIGNED_ROLE") else 0.


def role_terms(arm):
    return arm not in ("N_REF_MATCH","N_DIR_TASK")


def forward(arm,theta,phi,x,q):
    lo=low_bound(arm)
    ri=raw(theta,x,q);u=ri.clamp(lo,1.)
    U=q+u
    rd=raw(phi,x,U);d=rd.clamp(lo,1.)
    return u,U,d,U-d,ri,rd


def loss_terms(arm,y,u,U,d,V):
    ei=U-y
    ed=V-y
    task=ed.square()
    oi=.005*u.square()
    od=.005*d.square()
    if role_terms(arm):
        ri=.1*torch.where(ei<0,.8,.2)*ei.square()
        rd=.1*torch.where(ed<0,.2,.8)*ed.square()
    else:
        ri,rd=0.,0.
    ji=task+ri+oi
    jd=task+rd+od
    if arm=="N_TEAM":
        both=ji+rd+od
        return both,both
    return ji,jd


def tensor_data(d):
    return tuple(torch.as_tensor(d[k],dtype=torch.float32) for k in ("x","q","y"))


def slice_data(data,ids):
    return tuple(v[ids] for v in data)


def followers(arm,theta,phi,batches,full):
    pf=phi
    for x,q,y in batches:
        inner_theta=theta if full else tuple(t.detach() for t in theta)
        u,U,d,V,_,_=forward(arm,inner_theta,pf,x,q)
        jd=loss_terms(arm,y,u,U,d,V)[1]
        grads=torch.autograd.grad(jd.mean(),pf,create_graph=full)
        updated=tuple(v-.01*g for v,g in zip(pf,grads))
        pf=updated if full else tuple(v.detach().requires_grad_() for v in updated)
    return pf


def leader_obj(arm,theta,pf,b):
    x,q,y=b
    u,U,d,V,_,_=forward(arm,theta,pf,x,q)
    return loss_terms(arm,y,u,U,d,V)[0].mean()


def outer(arm,theta,phi,batches,b,probe=None):
    full=arm=="N_STACK"
    pf=followers(arm,theta,phi,batches,full)
    response=None
    if probe is not None and full:
        total=flat(torch.autograd.grad(leader_obj(arm,theta,pf,probe),theta,retain_graph=True)).detach()
        direct=flat(torch.autograd.grad(leader_obj(arm,theta,tuple(v.detach() for v in pf),probe),theta)).detach()
        resp=total-direct
        na,nb=float(direct.norm()),float(resp.norm())
        response=dict(direct_gradient_norm=na,response_term_norm=nb,
                      direct_response_cosine=float(torch.dot(direct,resp)/(na*nb)) if na and nb else None)
    ji=leader_obj(arm,theta,pf,b)
    gt=torch.autograd.grad(ji,theta)
    newtheta=tuple((v-.01*g).detach().requires_grad_() for v,g in zip(theta,gt))
    newphi=tuple(v.detach().requires_grad_() for v in pf)
    return newtheta,newphi,response


def local_probe(arm,theta,phi,b,leader,previous):
    x,q,y=b
    u,U,d,V,ri,rd=forward(arm,theta,phi,x,q)
    ji,jd=loss_terms(arm,y,u,U,d,V)
    action,vraw,parameters,loss=(u,ri,theta,ji) if leader else (d,rd,phi,jd)
    g=torch.autograd.grad(loss.sum(),action,retain_graph=True)[0].detach()
    gp=flat(torch.autograd.grad(loss.mean(),parameters)).detach()
    lo=low_bound(arm)
    a=action.detach()
    h=vraw.detach()
    interior=((h>lo)&(h<1)).numpy()
    proj=(a-(a-.01*g).clamp(lo,1.))/.01
    prev_boundary=(~previous) if previous is not None else None
    metrics=dict(raw_interior=float(interior.mean()),raw_below_or_at_lower=float((h<=lo).float().mean()),
                 raw_above_or_at_upper=float((h>=1).float().mean()),
                 mean_abs_boundary_distance=float(torch.minimum(abs(h-lo),abs(1-h)).mean()),
                 projected_gradient_abs_mean=float(proj.abs().mean()), projected_gradient_rms=float(proj.square().mean().sqrt()),
                 parameter_gradient_norm=float(gp.norm()),local_objective=float(loss.mean().detach()),
                 all_probe_samples=len(x),formerly_outside_count=int(prev_boundary.sum()) if previous is not None else None,
                 reentry_count=int((prev_boundary & interior).sum()) if previous is not None else None)
    return metrics,interior


@torch.no_grad()
def net_prediction(arm,state,x,q):
    theta,phi=state
    xx=torch.as_tensor(x,dtype=torch.float32)
    qq=torch.as_tensor(q,dtype=torch.float32)
    u,U,d,V,_,_=forward(arm,theta,phi,xx,qq)
    return tuple(v.numpy().astype(np.float64) for v in (u,U,d,V))


def train_net(i,env,arm):
    start=time.perf_counter()
    ds,ms=REPS[i];w=world_of(env);out=directory(i)/env
    data=arrays(i,env,("A_inner","B_outer","SELECT"))
    a,b,sel=(tensor_data(data[k]) for k in ("A_inner","B_outer","SELECT"))
    ai=batch_schedule(ds,ms,w,"A_inner",1200)
    bi=batch_schedule(ds,ms,w,"B_outer",400)
    theta,phi=init_heads(ms)
    init_digest=[arrhash(flat(v).detach().numpy()) for v in (theta,phi)]
    last=out/(arm+"_resume.pkl")
    step0=0;best=None;best_metric=float("inf");best_step=0;trace=[];prior=[None,None];prev_elapsed=0.
    if last.exists():
        s=loadp(last);step0=s["step"];theta,phi=(unpack(v) for v in s["state"])
        best,best_metric,best_step=s["best"],s["best_metric"],s["best_step"]
        trace,prior,prev_elapsed=s["trace"],s["prior"],s["elapsed"]
    for k in range(step0,400):
        checkpoint=(k+1)%50==0
        batches=[slice_data(a,ids) for ids in ai[3*k:3*k+3]]
        theta,phi,r=outer(arm,theta,phi,batches,slice_data(b,bi[k]),slice_data(b,slice(128)) if checkpoint else None)
        if checkpoint:
            Uq=net_prediction(arm,(theta,phi),data["SELECT"]["x"],data["SELECT"]["q"])[3]
            score=mse(Uq,data["SELECT"]["y"])
            if not np.isfinite(score): raise FloatingPointError((arm,k+1))
            if score<best_metric:
                best_metric,best_step=score,k+1
                best=(packed(theta),packed(phi))
            probe_start=time.perf_counter()
            il,prior[0]=local_probe(arm,theta,phi,slice_data(b,slice(128)),True,prior[0])
            dl,prior[1]=local_probe(arm,theta,phi,slice_data(a,slice(128)),False,prior[1])
            trace.append(dict(step=k+1,response_source_outer_start=k,select_mse=score,leader=il,follower=dl,
                              response=r,local_probe_seconds=time.perf_counter()-probe_start))
            dumpp(last,dict(step=k+1,state=(packed(theta),packed(phi)),best=best,best_metric=best_metric,best_step=best_step,
                            trace=trace,prior=prior,elapsed=prev_elapsed+time.perf_counter()-start))
    assert len(trace)==8 and best is not None
    dumpp(out/(arm+"_best.pkl"),best)
    putj(out/(arm+"_fit.json"),dict(method=arm,seconds=prev_elapsed+time.perf_counter()-start,outer_steps=400,
         inner_updates=1200,commits=400,init_digests=init_digest,init_seed=str(seed(ms,1,"neural_init")),
         batch_digests=[arrhash(ai),arrhash(bi)],selected_step=best_step,select_mse=best_metric,trace=trace))


def fit_c(i,env,prefix,pred_fit,pred_sel,fit_data,sel_data):
    ds,ms=REPS[i];w=world_of(env);start=time.perf_counter()
    (params,)=init_heads(ms,True)
    def cid_data(z,pred):
        return (torch.tensor(z["x"],dtype=torch.float32),torch.tensor(pred,dtype=torch.float32),
                torch.tensor(z["y"],dtype=torch.float32))
    x,q,y=cid_data(fit_data,pred_fit);xs,qs,ys=cid_data(sel_data,pred_sel)
    schedule=batch_schedule(ds,ms,w,"C_fit",300,True)
    # Use float64 references for C_select final-prediction MSE, while C forward is FP32.
    best=packed(params);best_score=mse(pred_sel,sel_data["y"]);best_step=0
    history=[[0,best_score]]
    for k,idx in enumerate(schedule,1):
        c=.1*torch.tanh(raw(params,x[idx],q[idx]))
        residual=y[idx]-q[idx]
        grads=torch.autograd.grad((c-residual).square().mean(),params)
        params=tuple((p-.01*g).detach().requires_grad_() for p,g in zip(params,grads))
        if k%50==0:
            with torch.no_grad():
                out=(.1*torch.tanh(raw(params,xs,qs))).numpy().astype(float)
            val=mse(pred_sel+out,sel_data["y"])
            if not np.isfinite(val): raise FloatingPointError((prefix,k))
            history.append([k,val])
            if val<best_score:
                best,best_step,best_score=packed(params),k,val
    return best,dict(prefix=prefix,steps=300,selected_step=best_step,select_mse=best_score,
                     history=history,seconds=time.perf_counter()-start,seed=str(seed(ms,1,"C_init")),
                     batch_digest=arrhash(schedule))


@torch.no_grad()
def corr_predict(params,x,q):
    return (.1*torch.tanh(raw(params,torch.tensor(x,dtype=torch.float32),torch.tensor(q,dtype=torch.float32)))).numpy().astype(float)
