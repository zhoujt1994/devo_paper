"""Figure 5G: expression of age genes over age in single cell type x region groups, real and predicted, along the two long rollouts.

Columns: C4b in oligodendrocytes of white matter (CC/ACO) and of cortex L2/3 (shared y axis), Fcrls in microglia of STR LS/NDB.
Rows: the rollout of batch A (start at 5.4 months) and of batch B (start at 4.3 months). Lines are the predictions of the three
methods from the start section; symbols are the real group means (open: training mouse, filled: held-out mouse, diamond: start).
The three examples are age genes with a monotonic change that was reported before (Spearman |rho| with age >= 0.6 in both rollouts).
The script also prints the real slope per 10 months of every drawn group.

Input   source_data/aging/d_trajectories.csv
Output  panels/Figure5/fig5g_monotonic_examples.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
from common.paths import SRC, out

import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.style
mpl.style.use("default"); mpl.rcParams["pdf.fonttype"]=42; mpl.rcParams["ps.fonttype"]=42
mpl.rcParams["font.family"]="sans-serif"; mpl.rcParams["font.sans-serif"]="Helvetica"; mpl.rcParams["font.size"]=7
import matplotlib.pyplot as plt
d=pd.read_csv(SRC/'aging'/'d_trajectories.csv',dtype={'start':str,'mouse':str})
PAN=[('Oligodendrocyte in CC/ACO','C4b','C4b, oligodendrocytes\nwhite matter (CC/ACO)'),('Oligodendrocyte in CTX_L2/3','C4b','C4b, oligodendrocytes\ncortex L2/3'),('Microglia in STR_LS/NDB','Fcrls','Fcrls, microglia\nstriatum (LS/NDB)')]
COL={'Linear sc':'#4c5f78','DEVO no-spatial':'#c79aac','DEVO spatial':'#a3405f'}; LAB={'Linear sc':'Linear sc','DEVO no-spatial':'Devo no spatial','DEVO spatial':'Devo spatial'}
fig,axs=plt.subplots(2,3,figsize=(6.2,3.6),sharex=True)
slopes=[]
for j,(g,gene,title) in enumerate(PAN):
    for i,(st,bl) in enumerate([('7','Batch A, start 5.4 mo'),('57','Batch B, start 4.3 mo')]):
        ax=axs[i,j]; x=d[(d.niche==g)&(d.gene==gene)&(d.start==st)]
        r=x[x.model=='DEVO spatial'].sort_values('age'); s0=r.start_real.iloc[0]; a0=4.3 if st=='57' else 5.4
        for m,c in COL.items():
            z=x[x.model==m].sort_values('age'); ax.plot(np.r_[a0,z.age],np.r_[s0,z.pred],c=c,lw=1.2,label=LAB[m])
        ax.plot(np.r_[a0,r.age],np.r_[s0,r.real],ls=':',c='k',lw=0.7)
        tr=r[~r.held]; he=r[r.held]
        ax.scatter(tr.age,tr.real,s=12,facecolor='white',edgecolor='k',lw=0.6,zorder=3,label='Real (training mouse)')
        ax.scatter(he.age,he.real,s=12,c='k',zorder=3,label='Real (held-out mouse)')
        ax.scatter([a0],[s0],marker='D',s=14,c='k',zorder=3,label='Start (held-out mouse)')
        slopes.append(dict(group=g,gene=gene,start=st,real_slope_per10mo=np.polyfit(np.r_[a0,r.age],np.r_[s0,r.real],1)[0]*10))
        if i==0: ax.set_title(title,fontsize=7)
        if j==0: ax.set_ylabel(f'{bl}\nmean expression')
        if i==1: ax.set_xlabel('Age (months)')
        for sp in ['top','right']: ax.spines[sp].set_visible(False)
for i in range(2):
    lo=min(axs[i,0].get_ylim()[0],axs[i,1].get_ylim()[0]); hi=max(axs[i,0].get_ylim()[1],axs[i,1].get_ylim()[1])
    axs[i,0].set_ylim(lo,hi); axs[i,1].set_ylim(lo,hi)
h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=6,frameon=False,fontsize=6)
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(out('Figure5','fig5g_monotonic_examples.pdf'),transparent=True,dpi=300); fig.savefig(out('Figure5','fig5g_monotonic_examples.png'),dpi=200)
print(pd.DataFrame(slopes).round(3).to_string(index=False))
