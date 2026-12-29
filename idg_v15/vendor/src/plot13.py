"""Descriptive effect and domain plots for the evidence archive."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from core13 import *
out=OUT/'analysis'
f=pd.read_csv(out/'primary_17.csv')
groups=[('Synthetic variance / compute / correction','VKCTB'),('NASA engine remaining life','R'),('KITTI car localization','L')]
fig,axs=plt.subplots(1,3,figsize=(13,6),gridspec_kw={'width_ratios':[2.3,1.1,1.1]},layout='constrained')
for ax,(title,letters) in zip(axs,groups):
    z=f[f.suite.isin(list(letters))].reset_index(drop=True)
    for k,r in z.iterrows():
        y=len(z)-1-k;lo=100*r.low/r.reference_score;hi=100*r.high/r.reference_score
        sig=r.holm<.05;color=('#07666a' if r.benefit>0 else '#993e27') if sig else '#77797c'
        ax.plot([lo,hi],[y,y],color=color,lw=1.5);ax.plot(r.relative_pct,y,'o',ms=6,color=color)
    ax.axvline(0,color='#333333',lw=.8);ax.set_title(title,fontsize=10);ax.set_yticks(np.arange(len(z)),list(z.id[::-1]));ax.set_ylim(-.85,len(z)-.15);ax.grid(axis='x',alpha=.22)
    ax.set_xlabel('Benefit (% of reference score)',fontsize=9)
fig.suptitle('17 prespecified comparisons | positive values favor the tested method',fontsize=13)
fig.savefig(out/'primary_effects.png',dpi=170);plt.close(fig)
