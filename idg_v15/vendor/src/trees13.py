"""Two matched depth-two updates per stage; enumerated leader/follower leaf responses."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from core13 import *
POLICIES=('SIGNED','ID','DI','PARALLEL','GAME','STOP')
def coords(z,p):return np.column_stack((z['x'],z['q'],p))
def stump(X,r,k):return DecisionTreeRegressor(max_depth=2,min_samples_leaf=24,random_state=k).fit(X,r)
def move(x,direction):
    if direction==1:return .5*np.clip(x,0,.5)
    if direction==-1:return .5*np.clip(x,-.5,0)
    return .5*np.clip(x,-.5,.5)
def game_leaf(ra,rb,k):
    g=.5*np.linspace(0,.5,17);u=g[:,None,None];down=g[None,:,None]
    ef=u-down-ra[None,None,:]
    Jd=np.mean(ef**2*(1+.1*np.where(ef<0,.2,.8)),axis=2)+.005*g[None,:]**2
    response=np.argmin(Jd,axis=1)
    ei=g[:,None]-rb[None,:]
    pI=.1*np.mean(ei**2*np.where(ei<0,.8,.2),axis=1)+.005*g**2
    assumed=response if k=='GAME' else np.repeat(response[0],len(g))
    cost=np.mean((g[:,None]-g[assumed,None]-rb[None,:])**2,axis=1)+pI
    i=int(np.argmin(cost));j=int(response[i]);return (g[i],g[j],i,j)
def run_step(state,z,p):
    k,first,second,d1,d2=state
    X=coords(z,p)
    if k in ('GAME','STOP'):
        ix=first.apply(X);val=np.array([second[j][0]-second[j][1] for j in ix]);return p+val
    a=move(first.predict(X),d1)
    v2=p if k=='PARALLEL' else p+a
    b=move(second.predict(coords(z,v2)),d2)
    return p+a+b
def fit(i,e):
    d=Data(i,e);dest=pf(i,e);az=d.make('treeA');bz=d.make('treeB')
    models={};traces={};durations={}
    for policy in POLICIES:
        ts=time.perf_counter();pa=az['q'].copy();pb=bz['q'].copy();st=[];ab=[]
        for j in range(4):
            RA=az['y']-pa;RB=bz['y']-pb
            # All policies receive the same supervised tree-A partition algorithm.
            tree=stump(coords(az,pa),RA,d.ms+13*j)
            if policy in ('GAME','STOP'):
                ia=tree.apply(coords(az,pa));ib=tree.apply(coords(bz,pb));lookup={}
                for leaf in np.unique(ia):
                    mask=ib==leaf;rb=RB[mask] if mask.any() else RB
                    lookup[leaf]=game_leaf(RA[ia==leaf],rb,policy)
                step=(policy,tree,lookup,0,0);ab.append({str(k):[float(a) for a in v] for k,v in lookup.items()})
            else:
                d1,d2={'SIGNED':(0,0),'ID':(1,-1),'DI':(-1,1),'PARALLEL':(1,-1)}[policy]
                p1=pb if policy=='PARALLEL' else pb+move(tree.predict(coords(bz,pb)),d1)
                tr2=stump(coords(bz,p1),bz['y']-p1,d.ms+13*j+1)
                step=(policy,tree,tr2,d1,d2)
            pa=run_step(step,az,pa);pb=run_step(step,bz,pb);st.append(step)
        models[policy]=st;traces[policy]=ab;durations[policy]=time.perf_counter()-ts
    pk(dest/'trees.pkl',models);jj(dest/'trees.json',dict(seconds=durations,grids=traces))
def outputs(models,z):
    ret={'Q0':z['q']}
    for policy,states in models.items():
        p=z['q'].copy()
        for j,state in enumerate(states,1):
            p=run_step(state,z,p)
            if j in [1,2,4]:ret[f'{policy}_{j}']=p
    return ret
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        fs=[ex.submit(fit,i,e) for i in range(SPEC['replicates']) for e in ENV]
        for f in fs:f.result()
    print('64 tree blocks complete')
