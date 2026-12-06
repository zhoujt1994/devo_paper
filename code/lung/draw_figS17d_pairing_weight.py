"""Figure S17D: map correlation in the held-out AIS patient (P3, 428 DEGs) as the weight on the relative arrangement of spots in the
optimal-transport pairing (alpha) varies. The same predictions are scored against the LUAD spots paired again at each alpha.

Left: mean correlation of the predicted with the real paired LUAD map, per method. Right: % of genes for which Devo spatial is closer
than Devo no spatial or than the precursor map; '*' marks P < 0.05, two-sided Wilcoxon signed-rank test over genes. The grey band
marks the alpha used for training (0.5).

Input   source_data/lung/score5l_pairing.csv (alpha, model, gene, r)
Output  panels/FigureS17/figS17d_pairing_weight.{pdf,png}; the tests are written to panels/FigureS17/S16D_pairing_weight_tests.csv
        (a copy is in source_data/lung/; the file name carries an earlier figure number)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))               # code/
from common.paths import SRC, out

import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib as mpl, matplotlib.style
mpl.style.use("default"); mpl.rcParams["pdf.fonttype"]=42; mpl.rcParams["ps.fonttype"]=42
mpl.rcParams["font.family"]="sans-serif"; mpl.rcParams["font.sans-serif"]="Helvetica"; mpl.rcParams["font.size"]=8
import matplotlib.pyplot as plt
D=pd.read_csv(SRC/'lung'/'score5l_pairing.csv'); P=D.pivot_table(index=['alpha','gene'],columns='model',values='r')
print(P.columns.tolist())
A=sorted(D.alpha.unique()); COL={'DEVO spatial':'#a3405f','DEVO no-spatial':'#c79aac','Copy source':'#4c5f78'}
LAB={'DEVO spatial':'Devo spatial','DEVO no-spatial':'Devo no spatial','Copy source':'Precursor map\n(= linear extrapolation)'}
rows=[]
for a in A:
    x=P.loc[a]
    for b in ['DEVO no-spatial','Copy source']:
        d=x['DEVO spatial']-x[b]; rows.append(dict(alpha=a,vs=b,frac=(d>0).mean()*100,p=wilcoxon(d).pvalue,n=len(d)))
T=pd.DataFrame(rows); T.to_csv(out('FigureS17','S16D_pairing_weight_tests.csv'),index=False); print(T.round(4).to_string())
fig,axs=plt.subplots(1,2,figsize=(5.4,2.3))
for m,c in COL.items(): axs[0].plot(A,[P.loc[a][m].mean() for a in A],'-o',c=c,ms=3,label=LAB[m])
axs[0].set_xlabel('Weight on spot arrangement in pairing (α)'); axs[0].set_ylabel('Mean map r with\nreal paired LUAD map'); axs[0].legend(frameon=False,fontsize=6)
for b,c in [('DEVO no-spatial','#c79aac'),('Copy source','#4c5f78')]:
    t=T[T.vs==b]; axs[1].plot(t.alpha,t.frac,'-o',c=c,ms=3,label='vs '+LAB[b].split('\n')[0])
    for _,r in t.iterrows(): axs[1].text(r.alpha,r.frac+1.5,'*' if r.p<0.05 else 'n.s.',ha='center',fontsize=6)
axs[1].axhline(50,c='0.6',ls='--',lw=0.7); axs[1].set_ylim(35,75); axs[1].set_xlabel('Weight on spot arrangement in pairing (α)'); axs[1].set_ylabel('Genes where Devo spatial\nis closer (%)'); axs[1].legend(frameon=False,fontsize=6,loc='lower right')
for ax in axs:
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.axvline(0.5,c='0.85',lw=3,zorder=0)
fig.tight_layout(); fig.savefig(out('FigureS17','figS17d_pairing_weight.pdf'),transparent=True,dpi=300); fig.savefig(out('FigureS17','figS17d_pairing_weight.png'),dpi=200)
