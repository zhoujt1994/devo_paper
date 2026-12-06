"""Write the input h5ads of the SE-600M encoder from one build of make_state_xsp.py (data preparation; step 2 of methods/2_10_baselines_state.md).

Inputs   <STATE_XSP>/data/dev.h5ad, <STATE_XSP>/infer/*.h5ad, <STATE_XSP>/pert_features.pt
Outputs  <STATE_SE_OUT>/data/dev.h5ad (X = expm1 of the log-normalised expression, obsm['X_hvg'] unchanged),
         <STATE_SE_OUT>/infer/*.h5ad, <STATE_SE_OUT>/pert_features.pt, <STATE_SE_OUT>/config.toml
Called by run_se_at.sh and run_se_rp_reuse.sh.

Notes of the original script
----------------------------
SE-input h5ads derived DIRECTLY from state_xsp (guarantees identical cells to the gene-space
cross-species run). .X = expm1(lognorm) [pseudo-counts; SE treats as counts via its log1p-undo
heuristic + is read-depth-aware], obsm['X_hvg'] = lognorm (the tx gene_decoder target). Same
obs/perts/config. Consistent train<->infer scale (per-stage h5ads have no raw layer)."""
import os, sys, shutil, numpy as np, anndata as ad
import os as _os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths
# Folder of the STATE data builds (work/baselines/state_data/; override with STATE_DATA_ROOT).
SD = os.environ.get("STATE_DATA_ROOT", str(bpaths.BL / "state_data"))
# paths overridable so the balanced build does not overwrite the released unbalanced data
XSP = _os.environ.get("STATE_XSP", f"{SD}/state_xsp")
OUT = _os.environ.get("STATE_SE_OUT", f"{SD}/state_se")
os.makedirs(f"{OUT}/data", exist_ok=True); os.makedirs(f"{OUT}/infer", exist_ok=True)

def to_se(src_h5, dst_h5):
    a = ad.read_h5ad(src_h5)
    ln = a.obsm["X_hvg"].copy()                 # lognorm genes (decoder target)
    a.X = np.clip(np.expm1(ln), 0, None).astype(np.float32)   # pseudo-counts for SE input
    a.obsm["X_hvg"] = ln
    a.write(dst_h5)
    return a.shape, float(a.X.max())

sh, mx = to_se(f"{XSP}/data/dev.h5ad", f"{OUT}/data/dev.h5ad")
print(f"train {sh} .X=expm1(lognorm) max {mx:.0f}, X_hvg=lognorm")
for f in sorted(os.listdir(f"{XSP}/infer")):
    to_se(f"{XSP}/infer/{f}", f"{OUT}/infer/{f}")
shutil.copy(f"{XSP}/pert_features.pt", f"{OUT}/pert_features.pt")
# config.toml with OUT path
open(f"{OUT}/config.toml", "w").write(
    f'[datasets]\ndev = "{OUT}/data"\n\n[training]\ndev = "train"\n\n[zeroshot]\n"dev.E7.5" = "val"\n\n[fewshot]\n')
print(f"wrote {len(os.listdir(f'{OUT}/infer'))} infer h5ads + pert_features + config (val=E7.5)")
