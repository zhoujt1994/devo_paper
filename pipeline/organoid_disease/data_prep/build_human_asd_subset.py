#!/usr/bin/env python
"""Human Autism pairs of the token model (step 2 of methods/3_08_asd_token_effect.md).

Rows of disease_v3C_trainset.zarr (build_disease_ot.py; Li 2023, couplings inside sequencing lanes) whose target frame is
"Autism spectrum disorder": healthy Control2 cell -> knockout cell at organoid day 120, species human. They are copied
unchanged into schwarz2_humanASD.zarr with the same arrays, so the mixture
    mouse wild-type time (schwarz_time.zarr) + human Autism pairs
trains the Autism token on HUMAN cells only; the mouse mutants are never seen. The mouse row of the token is a copy of the
human row (make_tokens_v2.py).

Input    SP.DIS/disease_v3C_trainset.zarr
Output   SP.ZARR/schwarz2_humanASD.zarr
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import numpy as np, zarr
from zarr.storage import LocalStore
DS = str(SP.ZARR)
g = zarr.open_group(str(SP.DIS / "disease_v3C_trainset.zarr"), mode="r")
dis = np.char.decode(np.asarray(g["disease"][:]), "ascii"); m = np.where(dis[:, 1] == "Autism spectrum disorder")[0]
print("rows", len(dis), "Autism rows", len(m))
out = f"{DS}/schwarz2_humanASD.zarr"; store = LocalStore(out); root = zarr.group(store=store, overwrite=True)
comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)
V = np.concatenate([np.asarray(g["video"][a:a + 20000])[(m[(m >= a) & (m < a + 20000)] - a)] for a in range(0, len(dis), 20000)])
assert len(V) == len(m); rs = np.expm1(V[:256].astype(np.float64).reshape(-1, V.shape[-1])).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3), (rs.min(), rs.max())
root.create_array("video", data=V, chunks=(64, 2, V.shape[2]), compressor=comp)
for k in ("stage", "species", "drug", "disease", "growth_factor", "real_cell_type", "neigh_graph"):
    a = np.asarray(g[k][:])[m]; root.create_array(k, data=a, chunks=(64, 2))
    if k in ("stage", "species", "drug", "disease"):
        u, c = np.unique(np.char.decode(a, "ascii"), axis=0, return_counts=True); print(" ", k, [(tuple(x), int(n)) for x, n in zip(u, c)][:4])
zarr.consolidate_metadata(store); print("HUMAN_ASD_DONE", V.shape)
