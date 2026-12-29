"""Immutable independent data, common frozen GBRT and statistical building blocks."""
import hashlib, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'src';OUT=ROOT/'results'
SPEC=json.loads((SRC/'protocol.json').read_text())
ENV=SPEC['environments']
TEST=('test','covShift','noiseShift')
def sha(b):return hashlib.sha256(b).hexdigest()
def seed(*parts):return int.from_bytes(hashlib.sha256(json.dumps([SPEC['namespace'],*parts],separators=(',',':')).encode()).digest()[:8],'big')
def rng(*parts):return np.random.default_rng(seed(*parts))
def ah(a):a=np.ascontiguousarray(a);return sha(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
def ids(i):return 801311+1009*i,13007+101*i
def pf(i,e):return OUT/f's{i:02d}'/e
def write(p,b):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
 tmp.write_bytes(b);os.replace(tmp,p)
def jj(p,v):write(p,json.dumps(v,ensure_ascii=False,allow_nan=False,default=lambda q:q.item(),sort_keys=True).encode())
def pk(p,v):write(p,pickle.dumps(v,protocol=5))
def get(p):return pickle.loads(Path(p).read_bytes())
def mse(a,b):return np.mean((np.asarray(a,dtype=float)-np.asarray(b,dtype=float))**2)
def design_seal():
 p=ROOT/'protocol_seal.json';v=json.loads(p.read_text());assert sha((SRC/'protocol.json').read_bytes())==v['sha256']
def draw(ds,role,e,labels=True):
 n=SPEC['roles'][role];x=rng(ds,role,'x').uniform(-1.,1.,(n,8))
 if role=='covShift':x[:,0]=2*np.sqrt((x[:,0]+1)/2)-1
 if not labels:return {'x':x}
 mean=2*x[:,0]+np.sin(np.pi*x[:,1])+.5*x[:,2]**2+.5*x[:,3]*x[:,4]
 sigma=(np.full(n,.4) if e.startswith('SYM') else .15+.75/(1+np.exp((-3 if role!='noiseShift' else 3)*x[:,0])))
 y=mean+sigma*rng(ds,role,'z1').standard_normal(n)
 ret={'x':x,'raw_y':y}
 if role in ('varFit','varSelect','scale',*TEST):
  y2=mean+sigma*rng(ds,role,'z2').standard_normal(n);ret['pair']=.5*(y-y2)**2
 if role in TEST:ret.update(true_mean=mean,true_var=sigma**2)
 return ret

def base(i):
 design_seal();ds,ms=ids(i);d=draw(ds,'base','SYM0');mean=d['raw_y'].mean();sd=d['raw_y'].std()
 model=GradientBoostingRegressor(n_estimators=64,learning_rate=.05,max_depth=2,min_samples_leaf=16,random_state=seed(ms,'base')%2**32)
 model.fit(d['x'],(d['raw_y']-mean)/sd)
 p=OUT/f's{i:02d}'/'base.pkl';pk(p,(model,mean,sd))
 jj(p.with_suffix('.json'),dict(data_seed=ds,model_seed=ms,training_x=ah(d['x']),train_y=ah(d['raw_y']),center=mean,sd=sd))
class Data:
 def __init__(self,i,e):
  self.i,self.e=i,e;self.ds,self.ms=ids(i);self.base,self.center,self.sd=get(OUT/f's{i:02d}'/'base.pkl')
  self.mem={};self.tbl={}
 def make(self,role,evaluate=False):
  if role in TEST and not (evaluate and (OUT/'release.json').is_file()):raise PermissionError(role)
  if role in self.mem:return self.mem[role]
  z=draw(self.ds,role,self.e);x=z['x']
  d={'x':x,'q':self.base.predict(x)-(.5 if self.e.endswith('D') else 0.),'y':(z['raw_y']-self.center)/self.sd}
  if 'pair' in z:d['t']=z['pair']/self.sd**2
  if 'true_mean'in z:d.update(f=(z['true_mean']-self.center)/self.sd,var=z['true_var']/self.sd**2)
  self.mem[role]=d;return d
 def schedule(self,role,kind,nsteps):
  key=(role,kind,nsteps)
  if key not in self.tbl:
   gen=rng(self.ds,self.ms,kind,role);n=SPEC['roles'][role]
   self.tbl[key]=np.concatenate([gen.permutation(n) for _ in range((128*nsteps+n-1)//n)]).reshape(-1,128)[:nsteps]
  return self.tbl[key]
def permutation(key,z,conditional=False):
 n=len(z[0]);r=rng(*key)
 if not conditional:return r.permutation(n)
 masks=[np.searchsorted(np.quantile(col,[.25,.5,.75]),col,side='right') for col in z[:2]]
 groups=masks[0]*4+masks[1];idx=np.arange(n)
 for group in np.unique(groups):
  ix=np.flatnonzero(groups==group);idx[ix]=r.permutation(ix)
 return idx
def capacity(scores,frac=.2):
 take=int(np.floor(frac*len(scores)));idx=np.argsort(-np.asarray(scores),kind='stable')[:take]
 result=np.zeros(len(scores),dtype=bool);result[idx]=True;return result
