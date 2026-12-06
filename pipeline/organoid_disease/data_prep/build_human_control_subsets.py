#!/usr/bin/env python
"""Human pairs of the two control disease tokens (step 2 of methods/3_08_asd_token_effect.md).

Specificity control of the ASD token: the same model is trained with the pairs of ANOTHER human disease (Schizophrenia,
Pitt-Hopkins syndrome) in place of the Autism pairs. The script writes schwarz2_human<TAG>.zarr (rows of
disease_v3C_trainset.zarr for one disease) and appends mouse rows for the two disease tokens (copies of the human rows) to
the disease table.

Inputs   SP.DIS/disease_v3C_trainset.zarr; SP.TAB/GPT_embeddings_disease_schwarz2.tsv (make_tokens_v2.py)
Outputs  SP.ZARR/schwarz2_humanSCZ.zarr, SP.ZARR/schwarz2_humanPTHS.zarr; SP.TAB/GPT_embeddings_disease_schwarz2.tsv (2 rows added)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import numpy as np, pandas as pd, zarr
from zarr.storage import LocalStore
DS = str(SP.ZARR); TAB = str(SP.TAB)
g = zarr.open_group(str(SP.DIS / "disease_v3C_trainset.zarr"), mode="r"); dis = np.char.decode(np.asarray(g["disease"][:]), "ascii")
comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)
for tag, d in (("SCZ", "Schizophrenia"), ("PTHS", "Pitt-hopkins syndrome")):
    m = np.where(dis[:, 1] == d)[0]; out = f"{DS}/schwarz2_human{tag}.zarr"; store = LocalStore(out); root = zarr.group(store=store, overwrite=True)
    V = np.concatenate([np.asarray(g["video"][a:a + 20000])[(m[(m >= a) & (m < a + 20000)] - a)] for a in range(0, len(dis), 20000)])
    rs = np.expm1(V[:256].astype(np.float64).reshape(-1, V.shape[-1])).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3)
    root.create_array("video", data=V, chunks=(64, 2, V.shape[2]), compressor=comp)
    for k in ("stage", "species", "drug", "disease", "growth_factor", "real_cell_type", "neigh_graph"):
        root.create_array(k, data=np.asarray(g[k][:])[m], chunks=(64, 2))
    zarr.consolidate_metadata(store); print(tag, V.shape, np.unique(np.char.decode(np.asarray(g["stage"][:])[m][:, 1], "ascii")), flush=True)
t = pd.read_csv(f"{TAB}/GPT_embeddings_disease_schwarz2.tsv", sep="\t", index_col=0); add = []
for d in ("Schizophrenia", "Pitt-hopkins syndrome"):
    if f"mouse_disease_{d}" not in t.index:
        r = t.loc[[f"human_disease_{d}"]].copy(); r.index = [f"mouse_disease_{d}"]; add.append(r)
if add:
    o = pd.concat([t] + add); o.index.name = t.index.name; o.to_csv(f"{TAB}/GPT_embeddings_disease_schwarz2.tsv", sep="\t")
print("CONTROL_SUBSETS_DONE", len(add))
