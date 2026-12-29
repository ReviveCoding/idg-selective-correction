"""Drive-disjoint localization on frozen, score-ordered Car detections and retained candidates."""
import csv,collections,time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,GradientBoostingRegressor
from core13 import *

DATA=ROOT/'input'/'kitti'; DEST=OUT/'vision'
BOX=['left','top','right','bottom'];VOTE=['vL','vT','vR','vB'];DESC=['neighbors','mean_conf','mean_iou','spread']
def load_inputs():
    imgs=pd.read_csv(DATA/'images.csv',dtype={'image':str,'drive':str})
    det=pd.read_csv(DATA/'detections.csv',dtype={'image':str})
    det['anchor']=det.groupby('image').cumcount()
    groups=sorted(imgs.drive.unique(),key=lambda s:seed('kitti-drive',str(s)))
    assert len(groups)==99 and len(imgs)==4669
    roles={g:r for r,sub in [('geometry',groups[:34]),('gain',groups[34:50]),('selection',groups[50:64]),('test',groups[64:])] for g in sub}
    imgs['role']=imgs.drive.map(roles);return imgs,det.merge(imgs,on='image',validate='many_to_one',sort=False),roles
def read_labels(imgs,role):
    if role=='test' and not (OUT/'release.json').exists():raise PermissionError('test labels')
    allowed=set(imgs.loc[imgs.role.eq(role),'image']);ans=collections.defaultdict(lambda:collections.defaultdict(list))
    with (DATA/'annotations.csv').open() as file:
        for row in csv.DictReader(file):
            if row['image'] in allowed:ans[row['image']][row['class']].append([float(row[k]) for k in BOX])
    return {key:{c:np.asarray(box,float).reshape(-1,4) for c,box in grp.items()} for key,grp in ans.items()}
EMPTY=np.empty((0,4))
def overlap(b,B):
    if len(B)==0:return np.zeros(0),np.zeros(0),np.zeros(0)
    inter=np.maximum(0,np.minimum(B[:,2:],b[2:])-np.maximum(B[:,:2],b[:2])).prod(1)
    area=max(1.e-9,np.prod(b[2:]-b[:2]));g=np.maximum(1.e-9,np.prod(B[:,2:]-B[:,:2],axis=1))
    return inter/(area+g-inter),inter/g,inter/area
def pair_metrics(a,b):
    wh=np.maximum(0,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2]));inter=wh.prod(1)
    aa=np.maximum(1.e-9,(a[:,2:]-a[:,:2]).prod(1));bb=np.maximum(1.e-9,(b[:,2:]-b[:,:2]).prod(1))
    return inter/(aa+bb-inter),inter/bb,inter/aa
def feat(tab,role,shuffle=False):
    box=tab[BOX].to_numpy();w,h=tab.w.to_numpy(float),tab.h.to_numpy(float)
    bw,bh=(box[:,2:]-box[:,:2]).T;hw=np.column_stack((bw,bh,bw,bh))
    geo=np.column_stack(((box[:,0]+box[:,2])/(2*w),(box[:,1]+box[:,3])/(2*h),bw/w,bh/h,np.log(bw/bh),
          box[:,0]/w,box[:,1]/h,(w-box[:,2])/w,(h-box[:,3])/h,tab.score.to_numpy(float)))
    cand=tab[VOTE+DESC].to_numpy(float).copy()
    if shuffle:
        ix=permutation(('kitti-vote',role),(tab.score.to_numpy(),np.log(bw*bh)),True);cand=cand[ix]
    cand[:,4]=np.log1p(cand[:,4])
    return box,hw,geo,np.column_stack((geo,cand)),cand[:,:4]*np.array([-1.,-1.,1.,1.])
def safe_box(tab,boxes):
    out=boxes.copy()
    for k,size in [(0,tab.w.to_numpy()),(1,tab.h.to_numpy())]:
        out[:,k]=np.clip(out[:,k],0,size-1);out[:,k+2]=np.minimum(size,np.maximum(out[:,k]+1,out[:,k+2]))
    return out
def match(tab,labels,coords=None,threshold=.1,ignore=False):
    box=tab[BOX].to_numpy() if coords is None else coords
    ass=np.full(len(box),-1,dtype=int);gt=np.full_like(box,np.nan);ignored=np.zeros(len(box),bool)
    scores=tab.score.to_numpy()
    for im,inds in tab.groupby('image',sort=False).indices.items():
        lab=labels.get(im,{});car=lab.get('Car',EMPTY);van=lab.get('Van',EMPTY);dc=lab.get('DontCare',EMPTY);used=np.zeros(len(car),bool)
        for j in inds[np.argsort(-scores[inds],kind='stable')]:
            iou,_,_=overlap(box[j],car);iou[used]=-1
            if len(iou) and iou.max()>=threshold:
                k=int(np.argmax(iou));ass[j]=k;used[k]=True;gt[j]=car[k]
            elif ignore:
                ignored[j]=(len(van)>0 and overlap(box[j],van)[0].max()>=threshold) or (len(dc)>0 and overlap(box[j],dc)[2].max()>=.5)
    return ass,gt,ignored
def tree(k):return HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=2.,learning_rate=.06,early_stopping=False,random_state=13013+k)
FAM=['SIGNED_GEO','SIGNED_EVIDENCE','VOTE_THEN_SIGNED','VOTE_SHUFFLED']
def channels(tab,role,k):
    raw,hw,g,x,v=feat(tab,role,k=='VOTE_SHUFFLED')
    ref=v if k in ('VOTE_THEN_SIGNED','VOTE_SHUFFLED') else np.zeros_like(v)
    return raw,hw,(g if k=='SIGNED_GEO' else x),ref
def family_pred(tab,role,model,k,gamma=None):
    raw,hw,X,ref=channels(tab,role,k);proj=np.column_stack([m.predict(X) for m in model['geom'][k]])
    mul=model['gamma'][k] if gamma is None else gamma
    return safe_box(tab,raw+hw*np.clip(ref+mul*proj,-.5,.5))
def matched_weights(tab,ok):
    drives=tab.drive.to_numpy()[ok];counts=collections.Counter(drives)
    w=np.array([1/counts[s] for s in drives]);return w/w.sum()
def fit():
    design_seal();ts=time.perf_counter();imgs,alltab,groups=load_inputs();model={'geom':{},'gamma':{}}
    subs={k:alltab.loc[alltab.role.eq(k)].reset_index(drop=True) for k in ['geometry','selection','gain']}
    matches={k:match(t,read_labels(imgs,k))[:2] for k,t in subs.items()}
    tr=subs['geometry'];val=subs['selection'];tg,tgt=matches['geometry'];ok=tg>=0
    vg,vgt=matches['selection'];vx=vg>=0;weights=matched_weights(val,vx)
    for k in FAM:
        raw,hw,X,ref=channels(tr,'geometry',k);target=np.clip((tgt[ok]-raw[ok])/hw[ok]-ref[ok],-.75,.75)
        model['geom'][k]=[tree(j).fit(X[ok],target[:,j]) for j in range(4)]
        def loss(g):
            boxes=family_pred(val,'selection',model,k,g);return -np.dot(weights,pair_metrics(boxes[vx],vgt[vx])[0])
        model['gamma'][k]=min([0,.25,.5,.75,1.],key=loss)
    gain=subs['gain'];gg,ggt=matches['gain'];use=gg>=0
    raw,hw,g,x,vote=feat(gain,'gain');heavy=family_pred(gain,'gain',model,'VOTE_THEN_SIGNED');reward=np.zeros(len(gain))
    reward[use]=pair_metrics(heavy[use],ggt[use])[0]-pair_metrics(raw[use],ggt[use])[0]
    model['gain']=GradientBoostingRegressor(n_estimators=60,learning_rate=.05,max_depth=2,min_samples_leaf=24,random_state=9013).fit(x,reward)
    DEST.mkdir(exist_ok=True);pk(DEST/'models.pkl',model)
    jj(DEST/'fit.json',dict(seconds=time.perf_counter()-ts,groups=groups,gamma=model['gamma'],
      training_counts={k:dict(detections=len(t),matched=int((matches[k][0]>=0).sum()),images=int(imgs.role.eq(k).sum())) for k,t in subs.items()}))
def evaluate():
    assert (OUT/'release.json').exists();ts=time.perf_counter();imgs,alltab,roles=load_inputs();tab=alltab.loc[alltab.role.eq('test')].reset_index(drop=True)
    test=imgs[imgs.role.eq('test')];lab=read_labels(imgs,'test');m=get(DEST/'models.pkl')
    raw,hw,g,x,vote=feat(tab,'test');ans={'RAW':raw,'FIXED_EXPAND':safe_box(tab,raw+.03*hw*np.array([-1,-1,1,1])),
      'VOTE':safe_box(tab,raw+hw*vote)}
    for k in FAM:ans[k]=family_pred(tab,'test',m,k)
    heavy=ans['VOTE_THEN_SIGNED'];ans['ALWAYS_HEAVY']=heavy.copy()
    gain=capacity(m['gain'].predict(x));rnd=capacity(rng('kitti-route','test').random(len(tab)))
    for k,mask in [('GAIN20',gain),('RANDOM20',rnd)]:ans[k]=np.where(mask[:,None],heavy,raw)
    ass,gt,_=match(tab,lab);use=ass>=0;drows=[];aprows=[];slice_rows=[];recrows=[];raw_match={}
    pred=tab[['image','drive','anchor','score']].copy();pred['gt_index']=ass;pred['route_gain']=gain;pred['route_random']=rnd
    for j,k in enumerate(BOX):pred['gt_'+k]=gt[:,j]
    n_gt=sum(len(v.get('Car',EMPTY)) for v in lab.values())
    for thr in [.5,.7]:
        base_match=match(tab,lab,raw,thr,True)[0];raw_match[thr]={(im,int(gi)) for im,gi in zip(tab.image,base_match) if gi>=0}
    for k,bs in ans.items():
        for j,t in enumerate(BOX):pred[k+'_'+t]=bs[:,j]
        sub=tab.loc[use,['drive','image']].reset_index(drop=True);iou,rec,prec=pair_metrics(bs[use],gt[use]);sub['iou']=iou;sub['region_recall']=rec;sub['region_precision']=prec;sub['region_f1']=2*iou/(1+iou)
        for drive,grp in sub.groupby('drive'):
            drows.append(dict(method=k,drive=drive,n=len(grp),**{v:grp[v].mean() for v in ['iou','region_recall','region_precision','region_f1']}))
        height=gt[use,3]-gt[use,1]
        b0=raw[use];b1=bs[use];yy=gt[use];ag=(yy[:,2:]-yy[:,:2]).prod(1)
        def inter(*boxes):
            left=np.maximum.reduce([bb[:,:2] for bb in boxes]);right=np.minimum.reduce([bb[:,2:] for bb in boxes])
            return np.maximum(0,right-left).prod(1)
        old=inter(yy,b0);new=inter(yy,b1);shared=inter(yy,b0,b1)
        recrows.append(dict(method=k,raw_missed_area=(ag-old).sum(),newly_covered_area=(new-shared).sum(),newly_lost_area=(old-shared).sum(),
             frac_of_raw_miss_recovered=(new-shared).sum()/(ag-old).sum(),frac_of_raw_covered_lost=(old-shared).sum()/old.sum(),
             area_net_recall=(new.sum()-old.sum())/ag.sum()))
        for name,sel in [('h<25',height<25),('25<=h<40',(height>=25)&(height<40)),('h>=40',height>=40)]:
            if sel.any():slice_rows.append(dict(method=k,height=name,n=sel.sum(),iou=iou[sel].mean(),region_recall=rec[sel].mean(),region_precision=prec[sel].mean()))
        for thr in [.5,.7]:
            a,_,ign=match(tab,lab,bs,thr,True);ids=np.flatnonzero(~ign);ids=ids[np.argsort(-tab.score.to_numpy()[ids],kind='stable')]
            tp=(a[ids]>=0).cumsum();fp=(a[ids]<0).cumsum();r=tp/n_gt;p=tp/np.maximum(1,tp+fp)
            ap=np.mean([p[r>=lev].max(initial=0.) for lev in np.linspace(0,1,101)]);T,F=int(tp[-1]),int(fp[-1])
            pairs={(im,int(gi)) for im,gi in zip(tab.image,a) if gi>=0}
            aprows.append(dict(method=k,threshold=thr,GT=n_gt,TP=T,FP=F,FN=n_gt-T,recovered_cars_vs_raw=len(pairs-raw_match[thr]),lost_cars_vs_raw=len(raw_match[thr]-pairs),ignored=int(ign.sum()),precision=p[-1],recall=r[-1],f1=2*T/(n_gt+T+F),ap101=ap))
    pred.to_csv(DEST/'test_predictions.csv.gz',index=False,float_format='%.12g')
    pd.DataFrame(drows).to_csv(DEST/'drive_metrics.csv',index=False);pd.DataFrame(aprows).to_csv(DEST/'detection_metrics.csv',index=False)
    pd.DataFrame(recrows).to_csv(DEST/'region_recovery.csv',index=False)
    pd.DataFrame(slice_rows).to_csv(DEST/'size_metrics.csv',index=False)
    jj(DEST/'test.json',dict(images=len(test),drives=test.drive.nunique(),drives_matched=len(set(tab.drive[use])),anchors=len(tab),matched=use.sum(),cars=n_gt,
            no_anchor_images=len(set(test.image)-set(tab.image)),gain_count=gain.sum(),random_count=rnd.sum(),route_overlap=(gain&rnd).sum(),seconds=time.perf_counter()-ts))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','evaluate']);mode=p.parse_args().mode
    (fit if mode=='fit' else evaluate)()
