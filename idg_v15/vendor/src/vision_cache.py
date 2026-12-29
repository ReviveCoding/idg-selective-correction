"""Generate read-only frozen COCO YOLOv8n Car proposals on the pre-existing KITTI TRAIN population."""
import argparse,base64,csv,hashlib,json,os,time,zipfile
from pathlib import Path
import numpy as np

def digest(b):return hashlib.sha256(b).hexdigest()
def arr_quant(v,w):
    order=np.argsort(v,kind='stable');return float(v[order[np.searchsorted(np.cumsum(w[order]),.80*w.sum(),side='left')]])

def ious(box,others):
    inter=np.maximum(0,np.minimum(box[2:],others[:,2:])-np.maximum(box[:2],others[:,:2])).prod(1)
    area=(box[2:]-box[:2]).prod();a=(others[:,2:]-others[:,:2]).prod(1)
    return inter/np.maximum(area+a-inter,1e-12)

def one_image(im,model,cv2,torch):
    h,w=im.shape[:2];scale=min(640/w,256/h);nw,nh=round(w*scale),round(h*scale)
    dx,dy=(640-nw)//2,(256-nh)//2
    canvas=np.full((256,640,3),114,np.uint8);canvas[dy:dy+nh,dx:dx+nw]=cv2.resize(im,(nw,nh))
    inp=torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
    with torch.inference_mode():res=model(inp)
    raw=res[0] if isinstance(res,(list,tuple)) else res;raw=raw[0].cpu().numpy().T
    assert raw.shape[1]==84,raw.shape
    labels=raw[:,4:].argmax(1);scores=raw[:,6];ok=(labels==2)&(scores>=.025)
    raw=raw[ok];scores=scores[ok].astype(float)
    if not len(scores):return []
    b=np.column_stack((raw[:,0]-raw[:,2]/2,raw[:,1]-raw[:,3]/2,raw[:,0]+raw[:,2]/2,raw[:,1]+raw[:,3]/2)).astype(float)
    b[:,[0,2]]=(b[:,[0,2]]-dx)*w/nw;b[:,[1,3]]=(b[:,[1,3]]-dy)*h/nh
    b[:,[0,2]]=b[:,[0,2]].clip(0,w);b[:,[1,3]]=b[:,[1,3]].clip(0,h)
    keep=(b[:,2]>b[:,0]+1)&(b[:,3]>b[:,1]+1);b=b[keep];scores=scores[keep]
    idx=np.argsort(-scores,kind="stable");idx=idx[scores[idx]>=.25];anchors=[]
    while len(idx) and len(anchors)<100:
        i=idx[0];anchors.append(i);idx=idx[1:];idx=idx[ious(b[i],b[idx])<=.60]
    rows=[]
    for i in anchors:
        box=b[i];ww,hh=box[2:]-box[:2];ov=ious(box,b);nei=np.flatnonzero((ov>=.30)&(np.arange(len(b))!=i))
        nei=nei[np.argsort(-scores[nei],kind="stable")[:48]]
        if len(nei):
            shift=(b[nei]-box)*np.array([-1.,-1.,1.,1.])/np.array([ww,hh,ww,hh])
            wgt=scores[nei];votes=[min(.35,max(0.,arr_quant(shift[:,j],wgt))) for j in range(4)]
            desc=[len(nei),wgt.mean(),np.average(ov[nei],weights=wgt),np.average(shift.std(1),weights=wgt)]
        else:votes=[0.]*4;desc=[0.]*4
        rows.append([*box,scores[i],*votes,*desc])
    return rows

def transfer(p):
    b=p.read_bytes();chunks=[b[i:i+12000] for i in range(0,len(b),12000)]
    (p.parent/'cache_b64.txt').write_text('\n'.join(base64.b64encode(c).decode() for c in chunks)+'\n',encoding='ascii')
    (p.parent/'cache_meta.json').write_text(json.dumps(dict(bytes=len(b),sha=digest(b),chunk=[digest(c) for c in chunks])),encoding='ascii')

def main():
    import cv2,torch,ultralytics
    from ultralytics import YOLO
    a=argparse.ArgumentParser();a.add_argument('workspace');a.add_argument('raw');args=a.parse_args()
    project=Path(args.workspace);raw=Path(args.raw)/"training";out=Path(__file__).resolve().parent
    ass=project/'eval_runs/kitti_drives_verified/training_assignments.json'
    all_ids=json.loads(ass.read_text(encoding='utf-8-sig'))
    taken={k:v["group"] for k,v in all_ids.items() if v["split"] in ("DET_FIT","ABC_FIT","EDGE_FIT")}
    assert len(taken)==4669 and len(set(taken.values()))==99
    pt=project/"work/pretrained/yolov8n.pt"; yolo=YOLO(str(pt));model=yolo.model.float().eval().cpu()
    assert yolo.names[2]=='car'
    torch.set_num_threads(2);cv2.setNumThreads(1);ts=time.perf_counter();I=[];D=[];G=[]
    for step,k in enumerate(sorted(taken)):
        image=cv2.imread(str(raw/'image_2'/(k+'.png')));assert image is not None,k
        h,w=image.shape[:2];I.append([k,taken[k],w,h])
        for b in one_image(image,model,cv2,torch):D.append([k,*b])
        # Annotations are kept in a different file and never passed to the detector.
        for line in (raw/'label_2'/(k+'.txt')).read_text().splitlines():
            z=line.split()
            if z[0] in ('Car','Van','DontCare'):G.append([k,z[0],*map(float,z[1:3]),*map(float,z[4:8])])
        if (step+1)%200==0:(out/'vision_progress.txt').write_text(str(step+1))
    groups=[('images',['image','drive','w','h'],I),('detections',['image','left','top','right','bottom','score','vL','vT','vR','vB','neighbors','mean_conf','mean_iou','spread'],D),
            ('annotations',['image','class','truncation','occlusion','left','top','right','bottom'],G)]
    for name,head,rows in groups:
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:wr=csv.writer(f);wr.writerow(head);wr.writerows(rows)
    meta=dict(images=len(I),drives=len(set(taken.values())),detections=len(D),label_rows=len(G),input_partition_sha=digest(ass.read_bytes()),weights_sha=digest(pt.read_bytes()),
        image_ids_sha=digest('\n'.join(sorted(taken)).encode()),torch=torch.__version__,ultralytics=ultralytics.__version__,cv2=cv2.__version__,seconds=time.perf_counter()-ts)
    (out/'detector_manifest.json').write_text(json.dumps(meta),encoding='utf8')
    target=out/'kitti_cache.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for n,_,_ in groups:z.write(out/(n+'.csv'),n+'.csv')
        z.write(out/'detector_manifest.json','detector_manifest.json')
    transfer(target);print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
