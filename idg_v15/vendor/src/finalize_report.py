"""Render report values and export both statistically distinct comparison families."""
import pandas as pd
from core13 import *
from report_tables import build,tab,fixed,pct
out=ROOT/'output';out.mkdir(exist_ok=True);D=OUT/'interval_supplement'
assert (D/'audit.json').exists() and (OUT/'analysis/audit.json').exists()
t=build();s=pd.read_csv(D/'summary.csv');r=[]
for noise,role,methods in [('SYM','test',['CONST','SPLINE_ORIGINAL','FLOOR15','SELECT_SCORE']),
                           ('HET','test',['CONST','SPLINE_ORIGINAL','FLOOR05','FLOOR15','LOG_SPLINE','SELECT_SCORE']),
                           ('HET','covShift',['SPLINE_ORIGINAL','FLOOR15','SELECT_SCORE']),
                           ('HET','noiseShift',['SPLINE_ORIGINAL','FLOOR15','SELECT_SCORE'])]:
    for method in methods:
        v=s[(s.noise==noise)&(s.role==role)&(s.arm==method)].iloc[0]
        tag={'test':'Baseline','covShift':'Covariate shift','noiseShift':'Reversed noise'}[role]
        r.append([('Homoskedastic' if noise=='SYM' else 'Heteroskedastic')+' '+tag,method,fixed(v.interval_score,3),fixed(v.width,3),pct(v.coverage),pct(v.worst)])
t['follow']=tab(['New test condition','Interval method','Interval score','Mean width','Coverage','Minimum bin coverage'],r)
raw=(ROOT/'report_text.md').read_text()
for k,v in t.items():
    match='{{'+k+'}}';assert raw.count(match)==1,k;raw=raw.replace(match,v)
assert '{{' not in raw and '}}' not in raw
(out/'IDG_v13_Results_EN.md').write_text(raw)
internal=pd.read_csv(OUT/'analysis/primary_17.csv');internal.insert(0,'family','original_Holm17')
ex=pd.read_csv(D/'contrasts2.csv').rename(columns={'ref':'reference','score':'method_score','refscore':'reference_score','holm_within_2':'holm'})
ex.insert(0,'family','fresh_followup_Holm2');ex.insert(1,'id',['I1','I2']);ex.insert(2,'suite','I')
ex['measure']='90pct_interval_score';ex['n']=16;ex['ties']=0
merged=pd.concat([internal,ex[internal.columns]],ignore_index=True)
merged.to_csv(out/'IDG_v13_Comparisons.csv',index=False);merged.to_csv(OUT/'analysis/registered_comparisons.csv',index=False)
