"""External engine-held-out validation: causal health coordinate and expected-degradation prior."""
import json,time,sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from core13 import *

NAMES=['BASE','SIGNED','AGE_PRIOR','CLOCK_PRIOR','CLOCK_SHUFFLED','CLOCK_ONLY']
def read_raw(domain,split):
 a=np.loadtxt(ROOT/'input'/'cmapss'/f'{split}_{domain}.txt');return a[np.lexsort((a[:,1],a[:,0]))]
def sample_indices(raw,units,kind,domain):
 idx=[];y=[];frac=[]
 for unit in units:
  ix=np.flatnonzero(raw[:,0]==unit);n=len(ix)
  if kind=='training':pos=np.unique(np.linspace(0,n-1,min(48,n)).round().astype(int))
  elif kind=='validation':pos=[int((n-1)*rng('rul-cut',domain,int(unit)).uniform(.4,.85))]
  else:pos=[n-1]
  idx.extend(ix[pos]);y.extend(n-1-np.asarray(pos));frac.extend((np.asarray(pos)+1)/n)
 return np.array(idx),np.array(y),np.array(frac)
def model(seednum=0,iterations=110):return HistGradientBoostingRegressor(max_iter=iterations,max_leaf_nodes=15,min_samples_leaf=24,learning_rate=.06,l2_regularization=2.,early_stopping=False,random_state=seednum)
class Feats:
 def fit(self,a):
  self.om=a[:,2:5].mean(0);self.os=np.maximum(a[:,2:5].std(0),.001)
  # Use the six known conditions only when the training base contains multiple altitude bands.
  self.cl=KMeans(n_clusters=6 if np.ptp(a[:,2])>5 else 1,random_state=13013,n_init=5)
  self.cl.fit((a[:,2:5]-self.om)/self.os);g=self.cl.labels_
  self.means=np.array([a[g==k,5:].mean(0) for k in range(self.cl.n_clusters)])
  overall=np.maximum(a[:,5:].std(0),.01)
  self.sd=np.array([np.maximum(a[g==k,5:].std(0),.02*overall+.001) for k in range(self.cl.n_clusters)])
  return self
 def transform(self,a):
  ops=(a[:,2:5]-self.om)/self.os;g=self.cl.predict(ops)
  z=np.clip((a[:,5:]-self.means[g])/self.sd[g],-12,12);ew=np.empty_like(z);chg=np.empty_like(z)
  for u in np.unique(a[:,0]):
   ix=np.flatnonzero(a[:,0]==u);w=z[ix];sm=w[0].copy();start=np.zeros(w.shape[1])
   for j,seen in enumerate(w):
    sm=.15*seen+.85*sm
    if j<5:start+=seen
    ew[ix[j]]=sm;chg[ix[j]]=sm-start/min(j+1,5)
  h=np.column_stack((ops,z,ew,chg));X=np.column_stack((h,a[:,1]/100))
  return X,h,g
def rm(y,p):return float(np.sqrt(mse(y,p)))
def transform_outputs(pack,raw,domain,action):
 X,h,reg=pack['tr'].transform(raw);allunits=np.unique(raw[:,0]).astype(int)
 units=pack['valid_units'] if action=='valid' else allunits
 ix,y,_=sample_indices(raw,units,'validation' if action=='valid' else 'test',domain)
 X,h,reg=X[ix],h[ix],reg[ix];cycle=raw[ix,1];q=pack['base'].predict(X)
 clk=pack['clock'].predict(h);pc=pack['isoc'].predict(clk);pa=pack['isoa'].predict(cycle)
 # Permute only inside the same operating-condition class; inputs to the shuffle are label free.
 sh=pc.copy();rg=rng('rul-shuffle',domain,action)
 for k in np.unique(reg):
  ii=np.flatnonzero(reg==k);sh[ii]=pc[rg.permutation(ii)]
 preds={'BASE':q,'CLOCK_ONLY':pc}
 for n,prior in [('SIGNED',np.zeros_like(q)),('AGE_PRIOR',pa),('CLOCK_PRIOR',pc),('CLOCK_SHUFFLED',sh)]:
  mat=np.column_stack((X,q,prior,prior-q if n!='SIGNED' else np.zeros_like(q)))
  pred=pack['res'][n].predict(mat)
  if action=='valid':
   gam=min([0.,.25,.5,.75,1.],key=lambda v:mse(np.maximum(0,q+v*pred),y)); pack['gamma'][n]=gam
  preds[n]=np.maximum(0,q+pack['gamma'][n]*pred)
 return pd.DataFrame(dict(unit=units,cycle=cycle,**preds))
def fit(domain):
 design_seal();ts=time.perf_counter();raw=read_raw(domain,'train')
 ids_=sorted(np.unique(raw[:,0]).astype(int),key=lambda k:seed('rul-split',domain,int(k)))
 n=len(ids_);b=ids_[:int(.55*n)];c=ids_[int(.55*n):int(.8*n)];v=ids_[int(.8*n):]
 tr=Feats().fit(raw[np.isin(raw[:,0],b)]);X,h,reg=tr.transform(raw)
 ib,yb,fb=sample_indices(raw,b,'training',domain);ic,yc,_=sample_indices(raw,c,'training',domain)
 base_model=model(91).fit(X[ib],yb)
 clock=model(92,90);oof=np.empty(len(ib));group=raw[ib,0].astype(int)
 for k in range(5):
  held=np.isin(group,b[k::5]);cm=model(92,90).fit(h[ib][~held],fb[~held]);oof[held]=cm.predict(h[ib][held])
 clock.fit(h[ib],fb);iso=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(oof,yb)
 age=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(raw[ib,1],yb)
 qc=base_model.predict(X[ic]);pc=iso.predict(clock.predict(h[ic]));pa=age.predict(raw[ic,1]);sh=pc.copy();rg=rng('rul-shuffle',domain,'train')
 for k in np.unique(reg[ic]):
  ii=np.flatnonzero(reg[ic]==k);sh[ii]=pc[rg.permutation(ii)]
 pack=dict(base=base_model,clock=clock,isoc=iso,isoa=age,tr=tr,res={},gamma={},valid_units=v)
 for name,prior in [('SIGNED',np.zeros_like(qc)),('AGE_PRIOR',pa),('CLOCK_PRIOR',pc),('CLOCK_SHUFFLED',sh)]:
  mat=np.column_stack((X[ic],qc,prior,prior-qc if name!='SIGNED' else np.zeros_like(qc)))
  pack['res'][name]=model(93,70).fit(mat,yc-qc)
 transform_outputs(pack,raw,domain,'valid')
 out=OUT/'rul';out.mkdir(exist_ok=True);pk(out/(domain+'.pkl'),pack)
 for target in [domain]+({'FD001':['FD003'],'FD002':['FD004']}.get(domain,[])):
  pred=transform_outputs(pack,read_raw(target,'test'),target,'test')
  pred.to_csv(out/(domain+'_'+target+'.csv'),index=False,float_format='%.17g')
 jj(out/(domain+'.json'),dict(split={k:[int(i) for i in x] for k,x in [('base',b),('correct',c),('validation',v)]},gammas=pack['gamma'],
    timestamp=time.time(),n_train_engines=n,conditions=tr.cl.n_clusters,clock_oof=True,seconds=time.perf_counter()-ts))
if __name__=='__main__':
 from rul13 import fit as train_fleet
 for d in ('FD001','FD002','FD003','FD004'):train_fleet(d);print(d,'trained',flush=True)
