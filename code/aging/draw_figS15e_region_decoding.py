"""Figure S15E: how well the brain region of a cell can be decoded from its own expression, from its niche (mean expression of the 48
nearest cells) and from both, per cell type (balanced accuracy; multinomial logistic regression, five-fold cross-validation grouped
by mouse). The dotted line of each cell type is the chance level, 1 / number of regions decoded for that cell type.

Input   source_data/aging/region_decoding.csv
Output  panels/FigureS15/figS15e_region_decoding.{pdf,png}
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
D=pd.read_csv(SRC/'aging'/'region_decoding.csv'); cts=['Astrocyte','Microglia','Oligodendrocyte','OPC','Neuron-Inhibitory','Neuron-Excitatory','Endothelial','Pericyte']
fig,ax=plt.subplots(figsize=(4.4,2.4)); w=0.26
for i,(f,c,l) in enumerate([('own','#c79aac','Own expression'),('niche','#a3405f','Niche (48 neighbors)'),('own+niche','#4c5f78','Own + niche')]):
    v=D[D.features==f].set_index('celltype').loc[cts].bal_acc; ax.bar(np.arange(len(cts))+(i-1)*w,v,w,color=c,label=l,edgecolor='k',lw=0.3)
ch=D.groupby('celltype').n_regions.first().loc[cts].rdiv(1)
for j,cv in enumerate(ch): ax.plot([j-0.42,j+0.42],[cv,cv],c='k',ls=':',lw=0.8)
ax.set_xticks(range(len(cts))); ax.set_xticklabels([c.replace('Neuron-','').replace('Inhibitory','Inhibitory neuron').replace('Excitatory','Excitatory neuron') for c in cts],rotation=90,ha='center',fontsize=6.5)
ax.set_ylabel('Region decoding\n(balanced accuracy)'); ax.set_ylim(0,1.0); ax.legend(frameon=False,fontsize=6,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.12))
for sp in ['top','right']: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(out('FigureS15','figS15e_region_decoding.pdf'),transparent=True,dpi=300); fig.savefig(out('FigureS15','figS15e_region_decoding.png'),dpi=200); plt.close(fig)
