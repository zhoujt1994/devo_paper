"""Figure S14C: mean absolute error of the predicted group means at the ages of the held-out mice, per method.

One group of bars per held-out age of the two long rollouts (batch A, batch B). The error is the mean, over cell type x region groups
and the 50 age genes, of |predicted - real| group-mean expression at that age (table built by build_heldout_substitution.py).

Input   source_data/aging/heldout_substitution_mae.csv
Output  panels/FigureS14/figS14c_heldout_ages.{pdf,png}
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
E=pd.read_csv(SRC/'aging'/'heldout_substitution_mae.csv',header=[0,1],index_col=0)
order=['DEVO spatial','DEVO no-spatial','Linear sc']
lab=['Devo spatial','Devo no spatial','Linear sc']
col=['#a3405f','#c79aac','#4c5f78']
fig,ax=plt.subplots(figsize=(3.2,2.4)); cols=list(E.columns); w=0.24
for i,(m,l,c) in enumerate(zip(order,lab,col)):
    ax.bar(np.arange(len(cols))+(i-1)*w,E.loc[m].values,w,color=c,label=l,edgecolor='k',lw=0.3,hatch='//' if 'Ref' in m else None)
ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"Batch {'B' if s=='57' else 'A'}\n{a} mo" for s,a in cols])
ax.set_ylabel('Mean absolute error\nat held-out age'); ax.legend(frameon=False,fontsize=6,bbox_to_anchor=(1.01,1),loc='upper left')
for sp in ['top','right']: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(out('FigureS14','figS14c_heldout_ages.pdf'),transparent=True,dpi=300); fig.savefig(out('FigureS14','figS14c_heldout_ages.png'),dpi=200); plt.close(fig)
