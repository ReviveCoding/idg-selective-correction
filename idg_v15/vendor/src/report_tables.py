"""Build numeric tables for the report from independently scored result files."""
import numpy as np
import pandas as pd
from core13 import *
AN=OUT/'analysis'
def tab(head,rows):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def fixed(x,n=5):return f'{x:.{n}f}'
def pct(x,n=2):return f'{100*x:.{n}f}%'
def small(x):
    if x>=.001:return f'{x:.3f}'
    return f'{x:.5f}'
def build():
    ef=pd.read_csv(AN/'primary_17.csv');raw=pd.read_csv(AN/'synthetic_metrics.csv');vision=pd.read_csv(OUT/'vision/drive_metrics.csv');det=pd.read_csv(OUT/'vision/detection_metrics.csv')
    eng=pd.read_csv(OUT/'rul/domain_metrics.csv');rec=pd.read_csv(OUT/'vision/region_recovery.csv');sup=pd.read_csv(OUT/'bias_supplement/summary.csv')
    primary=[]
    for z in ef.itertuples():
        n=2 if z.suite=='R' else 6
        verdict=('improved' if z.benefit>0 else 'worsened') if z.holm<.05 else 'unresolved'
        primary.append([z.id,z.method+' / '+z.reference,fixed(z.method_score,n),fixed(z.reference_score,n),
              ('+' if z.benefit>=0 else '−')+fixed(abs(z.benefit),n),f'[{fixed(z.low,n)}, {fixed(z.high,n)}]',small(z.holm),verdict])
    names=['CONST','RAW_XQV','CAL_XQV','CAL_PATH','CAL_CONDITIONAL','SPLINE_X'];V=raw[raw.suite.eq('V')]
    vm=V[V.role.eq('test')].groupby('arm').mean(numeric_only=True)
    vtable=tab(['Variance model','Paired target MSE','True variance MSE','Mean bias','Centered MSE','90% interval width'],[[k,*[fixed(vm.loc[k,c]) for c in ['mse','oracle_mse','mean_bias','centered_mse','width']]] for k in names])
    cov=[]
    for noise,envs in [('Homoskedastic',['SYM0','SYMD']),('Heteroskedastic',['HET0','HETD'])]:
        for k in ['CAL_PATH','SPLINE_X']:
            for role,name in [('test','Baseline'),('covShift','Covariate shift'),('noiseShift','Reversed noise' if noise=='Heteroskedastic' else 'Independent sample')]:
                z=V[V.role.eq(role)&V.arm.eq(k)&V.env.isin(envs)].mean(numeric_only=True)
                cov.append([noise,k,name,pct(z.coverage),pct(z.worst_coverage),fixed(z.width,3),fixed(z.oracle_mse)])
    comp=pd.read_csv(AN/'compute.csv').groupby('method').median(numeric_only=True)
    measures=raw[(raw.role=='test')&(raw.suite=='K')].groupby('arm').mse.mean();kr=[]
    for k in SPEC['K']['arms']:
        z=comp.loc[k];kr.append([k,int(z.steps),int(z.k3),int(z.work),fixed(z.seconds,2),fixed(measures[k],6)])
    cc=raw[raw.suite.eq('C')].groupby('arm').mean(numeric_only=True)
    cr=[[k,fixed(cc.loc[k,'mse'],6),fixed(cc.loc[k,'abs_move'],5),pct(cc.loc[k,'at90'])] for k in SPEC['C']['arms']]
    T=raw[raw.suite.eq('T')].groupby('arm').mse.mean()
    tr=[[k,*[fixed(T[k+'_'+str(pref)],6) for pref in [1,2,4]]] for k in SPEC['T']['arms']]
    bb=raw[raw.suite.eq('B')].groupby('arm').mean(numeric_only=True)
    br=[[k,int(bb.loc[k,'count_routed']),fixed(bb.loc[k,'mse'],6),fixed(bb.loc['LIGHT','mse']-bb.loc[k,'mse'],6)] for k in SPEC['B']['arms']]
    rt=eng[eng.train==eng.test].pivot(index='method',columns='test',values='rmse');rr=[]
    for k in SPEC['R']['arms']:
        sub=eng[(eng.method==k)&(eng.train==eng.test)]
        rr.append([k,*[fixed(rt.loc[k,fd],2) for fd in ['FD001','FD002','FD003','FD004']],fixed(np.sqrt(sub.mse.mean()),2),fixed(sub.mae.mean(),2)])
    xt=eng[eng.train!=eng.test].pivot(index=['train','test'],columns='method',values='rmse').reset_index()
    xr=[[getattr(r,'train')+' → '+getattr(r,'test'),*[fixed(getattr(r,k),2) for k in ['BASE','SIGNED','AGE_PRIOR','CLOCK_PRIOR']]] for r in xt.itertuples()]
    vv=vision.groupby('method').mean(numeric_only=True);dd=det.set_index(['method','threshold']);vr=[]
    for k in SPEC['L']['arms']:
        vr.append([k,*[fixed(vv.loc[k,col],4) for col in ['iou','region_recall','region_precision','region_f1']],*[fixed(dd.loc[(k,t),'ap101'],4) for t in [.5,.7]]])
    st=[]
    for pr in ['SPATIAL_PLUS','SPATIAL_MINUS','CONST_PLUS','CONST_MINUS']:
        s=sup[sup.profile.eq(pr)].set_index('reference');st.append([pr,fixed(s.ID_MSE.iloc[0],6),
                 *[f"{s.loc[k,'relative_pct']:+.2f}% ({int(s.loc[k,'wins'])}/16)" for k in ['SIGNED_TASK','SIGNED_ROLE','SIGNED_CAP_ROLE']]])
    names=['primary','variance','coverage','compute','correction','tree','routing','engines','transfer','localization','bias']
    values=[tab(['Contrast','Method / Control','Method','Control','Absolute gain','Pointwise 95% interval','Holm p','Result'],primary),vtable,
        tab(['Noise','Method','Test condition','Overall coverage','Minimum bin coverage','Mean width','True variance MSE'],cov),
        tab(['Policy','Training updates','K=3 count','Units used','Median seconds','MSE'],kr),
        tab(['Final correction','MSE','Mean absolute shift','At least 90% of cap'],cr),
        tab(['Method','One-step MSE','Two-step MSE','Four-step MSE'],tr),tab(['Policy','Selected out of 4,096','MSE','Gain over light model on all rows'],br),
        tab(['Method','FD001','FD002','FD003','FD004','Equal-weight RMSE','Equal-weight MAE'],rr),
        tab(['Transfer without refitting','Base model','Direct residual','Cycle prior','Health prior'],xr),
        tab(['Method','IoU','Region recall','Region precision','Region F1','AP@0.50','AP@0.70'],vr),
        tab(['Bias','Direction-constrained MSE','vs. bidirectional point loss','vs. matched role loss','vs. matched net range and role loss'],st)]
    return dict(zip(names,values))
if __name__=='__main__':
    r=build();directory=ROOT/'tables';directory.mkdir(exist_ok=True)
    for k,v in r.items():(directory/(k+'.md')).write_text(v+'\n')
