"""Figure 5K: predicted against real aging rate per cell type x region.

The aging rate is the slope of the age score against age (per 10 months) along a long rollout, for astrocytes, microglia,
oligodendrocytes and inhibitory neurons in each region. One dot is one cell type x region x rollout, coloured by region. The title of
each axes gives the median, over cell types, of the Pearson r across regions between predicted and real rate, for each batch.
The script draws Devo spatial and Devo no spatial side by side; the assembled figure stacks the two axes.

Input   source_data/aging/{regional_aging_slopes.csv, regional_aging_slope_agreement.csv}
Output  panels/Figure5/fig5k_regional_aging_rate.{pdf,png}
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
from common.paths import SRC, out

import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.style
mpl.style.use("default"); mpl.rcParams["pdf.fonttype"]=42; mpl.rcParams["ps.fonttype"]=42
mpl.rcParams["font.family"]="sans-serif"; mpl.rcParams["font.sans-serif"]="Helvetica"; mpl.rcParams["font.size"]=8
import matplotlib.pyplot as plt
C=SRC/'aging'
REG={'CTX_L1/MEN':'#c6cbe8','CTX_L2/3':'#7f89c4','CTX_L4/5/6':'#3c4380','STR_CP/ACB':'#a8d5a2','STR_LS/NDB':'#3f8a4a','CC/ACO':'#b5476b','VEN':'#e3a33b'}
S=pd.read_csv(C/'regional_aging_slopes.csv',dtype={'start':str}); T=pd.read_csv(C/'regional_aging_slope_agreement.csv',dtype={'start':str})
CT=['Astrocyte','Microglia','Oligodendrocyte','Neuron-Inhibitory']; s=S[S.celltype.isin(CT)]
fig,axs=plt.subplots(1,2,figsize=(5.2,2.6),sharex=True,sharey=True)
for ax,m in zip(axs,['Devo spatial','Devo no spatial']):
    for r,c in REG.items():
        x=s[s.region==r]; ax.scatter(x.Real,x[m],s=14,c=c,edgecolor='k',lw=0.3,label=r.replace('_',' '),rasterized=True)
    lim=[-0.03,0.13]; ax.plot(lim,lim,ls='--',c='0.6',lw=0.7); ax.set_xlim(lim); ax.set_ylim(lim)
    med=T[T.model==m].groupby('start').r.median()
    ax.set_title(f"{m}\nmedian r across regions\nbatch B {med.get('57',np.nan):.2f}, batch A {med.get('7',np.nan):.2f}",fontsize=7)
    ax.set_xlabel('Real aging rate\n(age score per 10 months)')
axs[0].set_ylabel('Predicted aging rate'); axs[1].legend(frameon=False,fontsize=6,bbox_to_anchor=(1.02,1),loc='upper left')
fig.tight_layout(); fig.savefig(out('Figure5','fig5k_regional_aging_rate.pdf'),transparent=True,dpi=300); fig.savefig(out('Figure5','fig5k_regional_aging_rate.png'),dpi=200); plt.close(fig)
