"""Frozen v1.2 neural prefix and value-of-computation versus schedule controls."""
import json,time,sys
import numpy as np
import torch
from core13 import *
sys.path.insert(0,str(SRC/'legacy'))
import neural as nn
from torch.nn import functional as F

def setup():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def init(ms,role):
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(seed(ms,role))
  layers=[torch.nn.Linear(13,16),torch.nn.Linear(16,1)] if role=='variance' else [torch.nn.Linear(9,32),torch.nn.Linear(32,32),torch.nn.Linear(32,1)]
  if role in ('I','D','C'):
   with torch.no_grad():
    if role=='C':layers[-1].weight.zero_()
    else:layers[-1].weight.uniform_(-.001,.001)
    layers[-1].bias.fill_(0. if role=='C' else .1)
  return tuple(v.detach().clone().requires_grad_(True) for layer in layers for v in layer.parameters())
def tensors(z):return tuple(torch.as_tensor(z[k],dtype=torch.float32) for k in ('x','q','y'))
def sel(st,s):return float(mse(nn.net_prediction('N_ALT',st,s['x'],s['q'])[3],s['y']))
def slice_t(z,i):return tuple(t[i] for t in z)
def pack(st):return tuple(nn.packed(v) for v in st)
def unpack(st):return tuple(nn.unpack(v) for v in st)
def fit(i,e,arm):
 setup();path=pf(i,e);p=path/(arm+'.pkl')
 if p.is_file() and p.with_suffix('.json').is_file():return
 start=time.perf_counter();d=Data(i,e);th,ph=init(d.ms,'I'),init(d.ms,'D')
 a,b,probe=[tensors(d.make(s)) for s in ('inner','outer','probe')];s=d.make('select')
 maxsteps=801
 A=torch.from_numpy(d.schedule('inner','neural',maxsteps*3));B=torch.from_numpy(d.schedule('outer','neural',maxsteps))
 P=torch.from_numpy(d.schedule('probe','policy',maxsteps))
 full=arm!='ALT';cap=2400 if full else 1600;thresholds=[cap*j/8 for j in range(1,9)]
 work=0.;it=0;best=None;val=float('inf');hist=[];blocks=[];tally={1:0,3:0}
 def checkpoint():
  nonlocal best,val
  v=sel((th,ph),s);hist.append((thresholds[len(hist)],it,work,v))
  if v<val:best,val=pack((th,ph)),v
 def ahead(amount):
  while len(hist)<8 and work+amount>thresholds[len(hist)]:checkpoint()
 def one(k):
  nonlocal work,it,th,ph
  cost=2*k+1 if full else k+1;ahead(cost)
  th,ph,_=nn.outer('N_STACK' if full else 'N_ALT',th,ph,[slice_t(a,v) for v in A[3*it:3*it+k]],slice_t(b,B[it]))
  it+=1;work+=cost;tally[k]+=1
  while len(hist)<8 and work==thresholds[len(hist)]:checkpoint()
 if arm in ('ALT','FIX1','FIX3'):
  k=1 if arm=='FIX1' else 3;w=2*k+1 if full else k+1
  while work+w<=cap:one(k)
 else:
  fee={'VALUE':28.,'PERMUTED':28.,'CHEAP':2.,'PERIODIC':0.}[arm];policy_rng=rng(d.ms,'permute-controller')
  while work+fee+32<=cap:
   ahead(fee);work+=fee;scores=[];high=[0,4]
   if arm!='PERIODIC':
    for j in range(8):
     t=it+j;pb=slice_t(probe,P[t]);xx,qq,yy=pb
     if arm=='CHEAP':
      with torch.no_grad():scores.append(float(((nn.forward('N_ALT',th,ph,xx,qq)[3]-yy)**2).mean()))
     else:
      ab=[slice_t(a,v) for v in A[3*t:3*t+3]]
      first=nn.followers('N_ALT',th,ph,ab[:1],False)
      third=nn.followers('N_ALT',th,first,ab[1:],False)
      with torch.no_grad():
       r1=((nn.forward('N_ALT',th,first,xx,qq)[3]-yy)**2).mean()
       r3=((nn.forward('N_ALT',th,third,xx,qq)[3]-yy)**2).mean()
      scores.append(float(r1-r3))
    rank=np.argsort(-np.array(scores),kind='stable')[:2]
    high=list(policy_rng.permutation(8)[rank]) if arm=='PERMUTED' else list(rank)
   blocks.append(dict(step=it,high=[int(k) for k in high],scores=scores))
   for j in range(8):one(3 if j in high else 1)
 while len(hist)<8:checkpoint()
 assert best is not None and hist[-1][1]<=it and all(w<=h for h,_,w,_ in hist)
 pk(p,best);jj(p.with_suffix('.json'),dict(arm=arm,rep=i,env=e,work=work,budget=cap,steps=it,K=tally,
   selected=min(hist,key=lambda v:v[-1])[1],trace=hist,blocks=blocks,seconds=time.perf_counter()-start))
def predict(st,x,q):
 z=nn.net_prediction('N_ALT',unpack(st),x,q);return z[0],z[2],z[3]

if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor,as_completed
 import argparse,os
 args=argparse.ArgumentParser();args.add_argument('--workers',type=int,default=6);a=args.parse_args()
 setup()
 for i in range(SPEC['replicates']):
  p=OUT/f's{i:02d}'/'base.pkl'
  if not p.exists():base(i)
 jobs=[(i,e,arm) for arm in ('ALT','FIX1','FIX3','PERIODIC','CHEAP','VALUE','PERMUTED') for i in range(SPEC['replicates']) for e in ENV]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  fut={pool.submit(fit,*j):j for j in jobs}
  for k,f in enumerate(as_completed(fut),1):
   f.result()
   if k%8==0 or k==len(jobs):print(k,len(jobs),fut[f],flush=True)
