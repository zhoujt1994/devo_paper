#!/usr/bin/env python
"""Human pairs of the mock token (step 2 of methods/3_08_asd_token_effect.md).

The Autism token is only seen with human Li 2023 cells at organoid day 120, so "Autism token minus healthy token" on mouse
cells can contain that CONTEXT next to the Autism effect. The mock (sham) token is trained in the same context with NO
knockout: a Control2 cell paired with another Control2 cell of the same lane (training split), labelled [healthy -> sham].
The sham label reuses the text row of a disease without training pairs ("Myotonic dystrophy"), copied to a mouse row.

Inputs   disease atlas on the model scale and its cell split (disease_common.load_atlas, atlas_split_masks);
         SP.TAB/GPT_embeddings_disease_schwarz2.tsv
Outputs  SP.ZARR/schwarz2_humanSHAM.zarr (55,000 pairs, as many as the Autism pairs); SP.TAB/GPT_embeddings_disease_schwarz2.tsv (1 row added)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import numpy as np, pandas as pd, zarr
from zarr.storage import LocalStore
import disease_common as C
DS = str(SP.ZARR); TAB = str(SP.TAB); N = 55000; SHAM = "Myotonic dystrophy"
a = C.load_atlas(); obs = a.obs; masks = C.atlas_split_masks(np.asarray(a.obs_names, dtype=str))
ctl = (obs["pub"] == "Li, 2023").values & obs["condition"].astype(str).str.startswith("Control").values & masks["train"]
lane = obs["sample"].astype(str).values; ct = obs["annot_level_2_plus"].astype(str).values; rng = np.random.default_rng(0)
idx = np.where(ctl)[0]; X = np.asarray(a.X[idx], np.float32); ln = lane[idx]; print("control training cells", len(idx), "lanes", len(set(ln)))
src = rng.integers(0, len(idx), N); tgt = np.empty(N, int)
for l in set(ln):
    pool = np.where(ln == l)[0]; m = np.where(ln[src] == l)[0]; t = rng.choice(pool, len(m))
    same = t == src[m]; t[same] = rng.choice(pool, int(same.sum()))                      # avoid most self pairs
    tgt[m] = t
V = np.stack([X[src], X[tgt]], axis=1); rs = np.expm1(V[:256].astype(np.float64).reshape(-1, V.shape[-1])).sum(1); assert np.allclose(rs, 1e4, rtol=1e-3)
print("mean pair difference, L2 over genes:", float(np.linalg.norm((V[:, 1] - V[:, 0]).mean(0))), "(a sham has none by construction)")
store = LocalStore(f"{DS}/schwarz2_humanSHAM.zarr"); root = zarr.group(store=store, overwrite=True)
comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)
root.create_array("video", data=V, chunks=(64, 2, V.shape[2]), compressor=comp); full = lambda v: np.full((N, 2), v)
for k, arr in (("stage", full("organoid culture day 120")), ("species", full("human")), ("drug", full("none")), ("disease", np.tile(["healthy", SHAM], (N, 1))),
               ("growth_factor", full("unknown")), ("real_cell_type", np.stack([ct[idx][src], ct[idx][tgt]], axis=1)), ("neigh_graph", full("none"))):
    root.create_array(k, data=np.char.encode(np.asarray(arr, dtype=str), "ascii", "replace"), chunks=(64, 2))
zarr.consolidate_metadata(store)
t = pd.read_csv(f"{TAB}/GPT_embeddings_disease_schwarz2.tsv", sep="\t", index_col=0)
if f"mouse_disease_{SHAM}" not in t.index:
    r = t.loc[[f"human_disease_{SHAM}"]].copy(); r.index = [f"mouse_disease_{SHAM}"]; o = pd.concat([t, r]); o.index.name = t.index.name; o.to_csv(f"{TAB}/GPT_embeddings_disease_schwarz2.tsv", sep="\t")
print("SHAM_DONE", V.shape)
