"""Full-image car detection with frozen geometry and independently switchable recovery."""
from pathlib import Path
import collections, json, pickle, zipfile
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import vision13 as v
from proposal_evidence import evidence
from vision_cache import ious
from core13 import seed
ROOT=Path(__file__).resolve().parents[1];V15=ROOT.parent/'idg_v15';OUT=ROOT/'out'/'vision';OUT.mkdir(exist_ok=True,parents=True)
SCALES=[.70,.85,1.15,1.30];geometry=pickle.loads((V15/'input/frozen/models.pkl').read_bytes());arch=pickle.loads((V15/'out/vision/policies.pkl').read_bytes())
COLUMNS=['image',*v.BOX,'score',*v.VOTE,*v.DESC,'drive','w','h']
def nms(arr,cut,over=.60):
    ids=np.flatnonzero(arr[:,4]>=cut);ids=ids[np.argsort(-arr[ids,4],kind='stable')];sel=[]
    while len(ids) and len(sel)<100:
        j=ids[0];sel.append(j);ids=ids[1:];ids=ids[ious(arr[j,:4],arr[ids,:4])<=over]
    return np.array(sel,dtype=int)
def source():
    orig=V15/'input/object';img=pd.read_csv(orig/'images.csv',dtype={'image':str,'drive':str});det=pd.read_csv(orig/'detections.csv',dtype={'image':str});tab=det.merge(img,on='image',sort=False)
    order=sorted(img.drive.unique(),key=lambda s:seed('kitti-drive',str(s)));train=tab[tab.drive.isin(order[34:50])].reset_index(drop=True)
    anns=pd.read_csv(orig/'annotations.csv',dtype={'image':str});anns=anns[anns.image.isin(train.image)]
    lab=labels(anns);assigned,g,_=v.match(train,lab);ok=assigned>=0;raw,geo,cand=candidates(train)
    def score(a):
        arr=np.zeros(len(train));arr[ok]=v.pair_metrics(a[ok],g[ok])[0];return arr
    ref=score(raw);mods=[]
    for i in range(cand.shape[1]):
        tg=score(cand[:,i])-ref
        mods.append(HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=8,min_samples_leaf=30,l2_regularization=4,learning_rate=.07,early_stopping=False,random_state=70).fit(geo,tg))
    return mods
def labels(anns):
    out=collections.defaultdict(dict)
    for (im,k),gr in anns.groupby(['image','class'],sort=False):out[im][k]=gr[v.BOX].to_numpy()
    return out
def candidates(tab):
    raw,_,geo,_,_=v.feat(tab,'v16');opts=[]
    for k in ['SIGNED_GEO','VOTE_THEN_SIGNED']:
        c=v.family_pred(tab,'v16',geometry,k)
        for w in [.25,.5,.75,1.]:opts.append(raw+w*(c-raw))
    wh=raw[:,2:]-raw[:,:2];ct=(raw[:,2:]+raw[:,:2])/2
    opts.extend(v.safe_box(tab,np.c_[ct-wh*z/2,ct+wh*z/2]) for z in SCALES)
    return raw,geo,np.stack(opts,1)
def menu(raw,cs,gain,idx,rate):
    sc=gain[:,idx];j=sc.argmax(1);val=sc[np.arange(len(raw)),j]
    a=np.argsort(-val,kind='stable')[:int(len(raw)*rate)];a=a[val[a]>0]
    out=raw.copy();out[a]=cs[a,idx[j[a]]];return out,a
def resolve(im,n):
    if im[0]=='O':return n
    return im[:4]
def meta(cohort):
    if cohort=='FRESH36':
        md=pd.read_csv(ROOT/'input/fresh_images.csv',dtype=str); md=md[['image','drive']]
        rows=[]
        with zipfile.ZipFile(ROOT/'input/object_labels.zip') as z:
            for im in md.image:
                for line in z.read('training/label_2/'+im[1:]+'.txt').decode().splitlines():
                    s=line.split()
                    if s[0] in ['Car','Van','DontCare']:rows.append([im,s[0],*map(float,s[4:8])])
        a=pd.DataFrame(rows,columns=['image','class',*v.BOX])
    else:
        rr=V15/'input';md=pd.read_csv(rr/'tracking/images.csv',dtype={'image':str,'drive':str});ds=pd.read_csv(rr/'tracking_drive_identity.csv',dtype={'sequence':str})
        ids=set(ds.loc[ds.previously_seen_drive.eq(int(cohort=='DEV15')),'sequence'])
        md=md.loc[md.drive.isin(ids),['image','drive']]
        a=pd.read_csv(rr/'tracking/annotations.csv',dtype={'image':str});a=a[a.image.isin(md.image)].copy()
    return md.reset_index(drop=True),labels(a)
# arm, source, confidence, max additions/image, predicted size, NMS, fraction of high-resolution passes
REC={'NONE':('low',.25,0,10000,.60,0),'LOW10_ALL':('low',.10,100,10000,.60,0)}
for cut in [.10,.05,.025]:
    for cap in [1,3,6]:REC[f'LOW{int(1000*cut):03d}_S{cap}']=('low',cut,cap,32,.60,0)
REC['LOW050_S3_N75']=('low',.05,3,32,.75,0)
for cap in [1,3]:
    REC[f'HIGH_S{cap}']=('high',.10,cap,40,.60,1.)
    REC[f'HIGH20_S{cap}']=('high',.10,cap,40,.60,.20)
def prepare(md):
    rows=[];extra={nm:[] for nm in REC};hr=[];uncert=[];time_rows=[]
    for im,dr in zip(md.image,md.drive):
        dat=np.load(ROOT/'input/proposals'/(im+'.npz'));lo=dat['low'];hi=dat['high'];height,width=dat['hw'];tt=dat['seconds'];time_rows.append([im,dr,*tt])
        ix=nms(lo,.25);r=lo[ix,:4]
        for j in ix:
            rows.append([im,*lo[j,:4],lo[j,4],*evidence(lo[:,:4],lo[:,4],j),dr,width,height])
        hiix=nms(hi,.25)
        hr.extend([im,*hi[j,:4],hi[j,4],dr] for j in hiix)
        small=(lo[:,3]-lo[:,1]<=32)&(lo[:,4]<.25)
        uncert.append(float(lo[small,4].max(initial=0)))
        cache={}
        for name,(st,cut,cap,h,nt,frac) in REC.items():
            if not cap:continue
            aa=lo if st=='low' else hi;key=(st,cut,h,nt)
            if key not in cache:
                # Check pre-NMS candidates directly so a weak overlapping small object may survive the looser NMS arm.
                valid=(aa[:,4]>=cut)&(aa[:,3]-aa[:,1]<=h)
                if st=='low':valid &= aa[:,4]<.25
                ideas=np.flatnonzero(valid);ideas=ideas[np.argsort(-aa[ideas,4],kind='stable')]
                keep=[];bases=r.copy()
                for j in ideas:
                    if len(bases) and np.max(ious(aa[j,:4],bases))>nt:continue
                    keep.append(j);bases=np.vstack((bases,aa[j,:4]))
                    if len(keep)>=100:break
                cache[key]=keep
            for j in cache[key][:cap]:
                extra[name].append([im,*aa[j,:4],min(.2499999,float(aa[j,4])),dr])
    cols=['image',*v.BOX,'score','drive'];ids=np.argsort(-np.array(uncert),kind='stable')[:int(.2*len(md))];allowed=set(md.image.iloc[ids])
    ext={k:pd.DataFrame(x,columns=cols) for k,x in extra.items()}
    for name in ext:
        if name.startswith('HIGH20_'):ext[name]=ext[name][ext[name].image.isin(allowed)]
    return pd.DataFrame(rows,columns=COLUMNS),ext,pd.DataFrame(hr,columns=cols),pd.DataFrame(time_rows,columns=['image','drive','low_s','high_s'])
def ap(tp,fp,gt,weight=None):
    if gt<=0:return np.nan
    if weight is not None:tp=tp*weight;fp=fp*weight
    a=np.cumsum(tp);b=np.cumsum(fp);precision=a/np.maximum(1.,a+b);rm=np.maximum.accumulate(precision[::-1])[::-1]
    ix=np.searchsorted(a,np.linspace(0,1,101)*gt-1.e-12);return np.r_[rm,0][ix].mean()
def assess(tab,lab,md,rawpairs,name,nbase,ncorr,passes):
    out=[];events={};drs=md.set_index('image').drive;drgt={dr:0 for dr in sorted(md.drive.unique())};small_gt={dr:0 for dr in drgt}
    for im,dr in drs.items():
        cars=lab.get(im,{}).get('Car',v.EMPTY);drgt[dr]+=len(cars);small_gt[dr]+=int(sum((cars[:,3]-cars[:,1])<25))
    for thr in [.5,.7]:
        ass,matched,ignored=v.match(tab,lab,threshold=thr,ignore=True)
        so=np.argsort(-tab.score.to_numpy(),kind='stable');ii=so[~ignored[so]]
        tp=(ass[ii]>=0);fp=(~tp);sm=tp&(matched[ii,3]-matched[ii,1]<25);T=len(tp);total=sum(drgt.values());hits={(im,int(g)) for im,g in zip(tab.image,ass) if g>=0}
        if rawpairs is None:ref=hits
        else:ref=rawpairs[thr]
        count=len(tp);pieces=pd.DataFrame(dict(drive=tab.drive.to_numpy()[ii],score=tab.score.to_numpy()[ii],tp=tp.astype('i1'),small=sm.astype('i1')))
        events[thr]=(pieces,hits);out.append(dict(arm=name,thr=thr,images=len(md),drives=len(drgt),raw_anchors=nbase,geometry_calls=ncorr,extra_boxes=len(tab)-nbase,high_passes=passes,gt=total,tp=int(tp.sum()),fp=int(fp.sum()),fn=total-int(tp.sum()),precision=tp.mean() if count else 0.,ap=ap(tp,fp,total),small_gt=sum(small_gt.values()),small_tp=int(sm.sum()),small_recall=sm.sum()/max(1,sum(small_gt.values())),recovered=len(hits-ref),lost=len(ref-hits),ignored=int(ignored.sum())))
    return out,events,drgt,small_gt
def run(cohort,models,chosen=None):
    md,lab=meta(cohort)
    import time
    deadline=time.monotonic()+900
    while any(not (ROOT/'input/proposals'/(name+'.npz')).is_file() for name in md.image):
        if time.monotonic()>deadline:raise RuntimeError('Missing detector outputs for '+cohort)
        time.sleep(3)
    t,extra,high,times=prepare(md);raw,geo,c=candidates(t)
    gs=np.column_stack([m.predict(geo) for m in models]);ao=np.column_stack([arch['models'][j,k,'raw'].predict(geo) for j in range(2) for k in range(4)]);base=t[['image',*v.BOX,'score','drive']].copy()
    allopts={'RAW':(raw,np.array([],int)),'ARCH8':menu(raw,c,ao,np.arange(8),.2)}
    for f in [.1,.2,.4]:
        for name,ix in [('GEO8',np.arange(8)),('GEO12',np.arange(12)),('FULL2',np.array([3,7])),('FULL6',np.array([3,7,8,9,10,11]))]:
            allopts[name if f==.2 else f'{name}_{int(100*f)}']=menu(raw,c,gs,ix,f)
    rows=[];evs={};rp=None;tdir=OUT/cohort;tdir.mkdir(exist_ok=True)
    def ev(tab,name,nc,hp,store=True):
        nonlocal rp,gt,sg
        out,evv,gt,sg=assess(tab,lab,md,rp,name,len(t),nc,hp);rows.extend(out)
        if rp is None:rp={k:j[1] for k,j in evv.items()}
        if store:
            pass
            evv[.7][0].to_csv(tdir/(name+'_events.csv.gz'),index=False)
    gt={};sg={}
    for name,(box,ids) in allopts.items():
        bb=base.copy();bb.loc[:,v.BOX]=box;ev(bb,name,len(ids),0)
    bg=base.copy();bg.loc[:,v.BOX]=allopts['GEO12'][0];calls=len(allopts['GEO12'][1])
    for name,ex in extra.items():
        hp=int(.2*len(md)) if name.startswith('HIGH20') else (len(md) if name.startswith('HIGH') else 0)
        for prefix,base_t,nc in [('G12',bg,calls),('RAW',base,0)]:
            tab=base_t if ex.empty else pd.concat((base_t,ex),ignore_index=True);ev(tab,prefix+'_'+name,nc,hp)
    ev(high,'HIGH_ONLY',0,len(md));df=pd.DataFrame(rows)
    if chosen is None:
        sub=df[df.thr.eq(.7)&df.arm.str.startswith('G12_')];baseline=float(sub.loc[sub.arm=='G12_NONE','precision'].iloc[0])
        feasible=sub[(sub.precision>=baseline-.02)&(sub.extra_boxes<=len(md))]
        chosen=feasible.sort_values(['ap','high_passes','extra_boxes'],ascending=[False,True,True],kind='stable').iloc[0].arm
    df['selected_arm']=chosen;df.to_csv(tdir/'metrics.csv',index=False);md.to_csv(tdir/'images.csv',index=False);times.to_csv(tdir/'times.csv',index=False)
    pd.DataFrame([(d,gt[d],sg[d]) for d in gt],columns=['drive','gt','small_gt']).to_csv(tdir/'denominators.csv',index=False)
    if cohort=='OLD6':
        r=df[(df.thr==.7)&df.arm.eq('RAW')].iloc[0]; assert r['gt']==412 and r.tp==160 and abs(r.ap-.343527)<1e-6
        r=df[(df.thr==.7)&df.arm.eq('GEO12')].iloc[0];assert abs(r.ap-.368472)<1e-6
    print(cohort,len(md),chosen,flush=True);return chosen
if __name__=='__main__':
    models=source();(OUT/'gain_models.pkl').write_bytes(pickle.dumps(models,protocol=5));ch=run('DEV15',models);(OUT/'selected.json').write_text(json.dumps({'development_drive_count':15,'chosen':ch}))
    run('OLD6',models,ch);run('FRESH36',models,ch)
