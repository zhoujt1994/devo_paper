#!/usr/bin/env python
"""STATE inference with the source cells of the evaluation as control cells, in row order (inference; steps 6 and 7 of methods/2_10_baselines_state.md).

  usage: python state_aligned_infer.py [mouse|zebrafish|t3b]      (called by run_state_infer.sh; imported by the rollout driver)
Environment  STATE_MD (run folder with pert_onehot_map.pt and batch_onehot_map.torch), STATE_CKPT (checkpoint),
             STATE_PERT_FEATURES (pert_features.pt of the build that the arm was trained on), STATE_PRED_TAG (output name),
             STATE_USE_LATENT / STATE_SE_INPUT (set by the launcher from the embed key), INFER_FORCE=1 (ignore finished targets),
             STATE_NO_RUN=1 (load the model and define predict() only; used by the rollout driver)
Inputs   mouse / zebrafish: work/embryo/scores/ref/test_zarrs/ (frame 0 = 2,500 source cells per pair); for the SE arm the same
         cells from <state_data>/se_eval/ (obsm['X_se']).   t3b: work/embryo/scores/t34/seed_t34_e125_exact.npz (12,000 cells);
         for the SE arm <state_data>/se_eval/_t3b_seed.h5ad
Outputs  work/baselines/predictions/state/pred_<tag>_<target>_unknown.npy (mouse), pred_<tag>_zebra_<target>_unknown.npy,
         work/baselines/predictions/state/t34/pred_<tag>_tde125_E13.5_unknown.npy.   Values are clipped to [0, 14].

Notes of the original script
----------------------------
STATE inference that actually predicts, and is row-aligned to the eval zarr.

TWO bugs in the previous `state tx infer` path, both silent:

1. NO CONTROL CELLS -> pure passthrough. The infer h5ads label every cell `to_<target>`, so
   `_infer.py:704` finds `control=0`, prints "no control cells available anywhere; leaving rows
   unchanged", and `sim_obsm`, initialised at :717 as a COPY OF THE INPUT, is written out
   untouched.

2. RANDOM BASAL -> no row correspondence. Even with a control pool, `_infer.py:814` draws
   `rng.choice(grp_ctrl_pool, size=win_size, replace=True)`, so prediction row i descends from a
   random control cell. T4/T5 pair the eval zarr's per-row source cell type with prediction row
   i (`compute_ct_transition.py:107`), so CLI output can never score that metric correctly.

Fix: drive `model.predict_step` directly with ctrl_cell_emb = the eval zarr's frame-0 source
cells IN ORDER. Same model, same one-hot maps, same window size as the CLI -- only the basal
selection is deterministic and aligned. Windows are contiguous slices, so row i of the output
is the prediction for row i of the source.

Usage: python state_aligned_infer.py [mouse|zebrafish]
"""
import os, sys, pickle, numpy as np, torch, zarr, yaml
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths
# Folder of the STATE data builds (work/baselines/state_data/; override with STATE_DATA_ROOT).
SD = os.environ.get("STATE_DATA_ROOT", str(bpaths.BL / "state_data"))

SP = sys.argv[1] if len(sys.argv) > 1 else "mouse"
# In SE mode the model INPUT is 2058-dim (X_se) but the OUTPUT is 1925 genes, so the shape
# assert inside predict() must check the GENE width, not the input width.
# STATE_OUT_DIM overrides the expected OUTPUT width. The default assumes SE input implies a
# gene-width output, which holds for output_space=gene (a trained gene_decoder maps latent ->
# genes) but NOT for output_space=embedding, where the model emits SE space (2058) and the gene
# mapping happens afterwards via SE's frozen decoder. Set STATE_OUT_DIM=2058 for that arm.
GENE_DIM = (int(os.environ["STATE_OUT_DIM"]) if os.environ.get("STATE_OUT_DIM")
            else (1925 if os.environ.get("STATE_SE_INPUT") == "1" else None))
# "t3b" = the balanced 12k E12.5 seed pool used by the temporal-dynamics one-step panel, NOT
# the held-out eval zarrs. Same shared seed file every model uses (md5 4a95a4a7b6e3), so the
# STATE row is scored on identical cells to every Devo arm.
T3B_SEED = str(bpaths.T34_DIR / "seed_t34_e125_exact.npz")
T3B_OUT = str(bpaths.pred_dir("state", "t34") / "pred_state_alnZ_bal_tde125_E13.5_unknown.npy")
# STATE_MD / STATE_CKPT / STATE_TAG let a checkpoint SWEEP reuse this script. They must be
# overridable here rather than the sweep calling `state tx infer` directly: that CLI is a silent
# passthrough on these h5ads (no control cells -> sim_obsm, a copy of the input, is written out
# unchanged), which is the bug this script exists to work around. A sweep that bypasses it gets
# byte-identical predictions for every checkpoint and never notices.
# Release: the three locations are required (the original fell back to an early run that is not part of the benchmark).
MD = os.environ["STATE_MD"]
CKPT = os.environ["STATE_CKPT"]
TAG_SUFFIX = os.environ.get("STATE_TAG", "")   # e.g. "_it24000", appended to output names
TZD = str(bpaths.TEST_ZARR)
EP = str(bpaths.pred_dir("state"))

MOUSE = [("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"),
         ("E8.25", "E8.0"), ("E8.5a", "E8.25"), ("E13.5", "E12.5")]
# (target, zarr/h5ad name, SOURCE STAGE). The third field is the source stage as a LABEL, carried
# explicitly rather than parsed back out of the zarr name: a source-conditioned arm keys its
# features on "<src>_to_<tgt>", and feeding it the zarr name built "zebrafish_hpf4.3_hpf4.8_to_
# hpf4.8", which is in no feature file, so every expr/src zebrafish job died on `pert 'to_hpf4.8'
# not in pert features`. Mouse already passes a bare stage; this makes zebrafish match.
ZEBRA = [("hpf4.8", "zebrafish_hpf4.3_hpf4.8", "hpf4.3"), ("hpf7", "zebrafish_hpf6_hpf7", "hpf6"),
         ("hpf8", "zebrafish_hpf7_hpf8", "hpf7"), ("hpf11", "zebrafish_hpf10_hpf11", "hpf10"),
         ("hpf12", "zebrafish_hpf11_hpf12", "hpf11")]

from state.tx.models.state_transition import StateTransitionPerturbationModel

model = StateTransitionPerturbationModel.load_from_checkpoint(CKPT)
model.eval()
dev = next(model.parameters()).device
SET_LEN = getattr(model, "cell_sentence_len", 256)
uses_batch = getattr(model, "batch_encoder", None) is not None
# Print the ACTUAL checkpoint. This used to be the literal string "best.ckpt" regardless of what
# STATE_CKPT pointed at, so every log claimed "best" while loading last/step*.ckpt -- a provenance
# line that silently lied to anyone auditing which weights produced a prediction.
print(f"loaded {CKPT} | device={dev} set_len={SET_LEN} batch_encoder={uses_batch} "
      f"output_space={getattr(model,'output_space',None)}", flush=True)

# Perturbation features are 5-dim FOURIER TIME encodings, not one-hots (pert_encoder.0.weight
# is (768,5) and several labels share an argmax dim), so held-out timepoints ARE representable by
# interpolation. Use the training-time `perturbation_features_file` rather than the run dir's
# pert_onehot_map.pt: the two agree exactly on all 30 shared keys, but only the former carries the
# 5 zebrafish held-out targets (to_hpf*), which the run-dir map dropped.
# STATE_PERT_FEATURES points at the features the ARM WAS TRAINED WITH. Hardcoding one path was
# safe only while every arm shared the same encoding: the adjacent and rp builds agree on the
# `to_<target>` labels, so the assertion below passed and the wrong-file risk never showed. It is
# not safe across arms with different conditioning -- a 1-dim or 3-dim feature set read against the
# 5-dim file fails with a bare broadcast error, and a same-width-but-different-values file would
# not fail at all. Release: the variable is required.
_PF = os.environ["STATE_PERT_FEATURES"].strip()
print(f"[infer] pert features: {_PF}", flush=True)
pert_map = torch.load(_PF, map_location="cpu", weights_only=False)
_run_map = torch.load(f"{MD}/pert_onehot_map.pt", weights_only=False)
for _k in _run_map:
    if _k in pert_map:
        assert np.allclose(np.asarray(pert_map[_k], dtype=np.float32),
                           np.asarray(_run_map[_k], dtype=np.float32), atol=1e-6), \
            f"pert feature mismatch for {_k}"
batch_map = torch.load(f"{MD}/batch_onehot_map.torch", map_location="cpu", weights_only=False)


def onehot_idx(v):
    if torch.is_tensor(v) and v.ndim == 1:
        return int(torch.argmax(v).item())
    if isinstance(v, np.ndarray) and v.ndim == 1:
        return int(v.argmax())
    return int(v)


bidx = {str(k): onehot_idx(v) for k, v in batch_map.items()} if batch_map else {}
print(f"batch map: {bidx}", flush=True)
# "t3b" is a PANEL, not a species -- it runs mouse cells, so only check real species
_sp_key = "mouse" if SP == "t3b" else SP
assert _sp_key in bidx, f"species '{_sp_key}' not in batch one-hot map {list(bidx)}"


@torch.no_grad()
def _resolve_label(pert_label, src_stage=None):
    """Arms conditioned on the SOURCE use '<src>_to_<tgt>' labels; target-only arms use 'to_<tgt>'.
    Pick whichever the loaded feature file actually contains, so one inference path serves both."""
    if pert_label in pert_map:
        return pert_label
    if src_stage and pert_label.startswith("to_"):
        cand = f"{src_stage}_to_{pert_label[3:]}"
        if cand in pert_map:
            return cand
    return pert_label


def predict(X, pert_label, species, src_stage=None):
    pert_label = _resolve_label(pert_label, src_stage)
    assert pert_label in pert_map, f"pert '{pert_label}' not in pert features"
    vec = torch.as_tensor(np.asarray(pert_map[pert_label], dtype=np.float32)).float()
    # In SE mode X is the 2058-dim embedding but the model returns 1925 GENES, so the output
    # buffer must be gene-width, not input-width (np.empty_like(X) gave a broadcast error).
    out = np.empty((X.shape[0], GENE_DIM if GENE_DIM else X.shape[1]), dtype=np.float32)
    for s in range(0, len(X), SET_LEN):
        e = min(s + SET_LEN, len(X))
        w = e - s
        batch = {"ctrl_cell_emb": torch.tensor(X[s:e], dtype=torch.float32, device=dev),
                 "pert_emb": vec.unsqueeze(0).repeat(w, 1).to(dev),
                 "pert_name": [pert_label] * w}
        if uses_batch:
            batch["batch"] = torch.full((w,), bidx[species], dtype=torch.long, device=dev)
        bo = model.predict_step(batch, batch_idx=0, padded=False)
        # STATE_USE_LATENT=1 takes the model's LATENT prediction instead of the gene_decoder output.
        # For embed_key=X_hvg the latent IS the 1925-dim lognorm gene space, so the decoder is an
        # extra layer -- and it was never trained: the decoder loss at state_transition.py:627 is
        # gated on `"pert_cell_counts" in batch`, which never fired (no decoder loss column exists
        # in metrics.csv). The MAIN loss is SamplesLoss on the latent, which is why training
        # converged normally while decoded output stayed gene-uncorrelated (profile pearson 0.007).
        # Does NOT apply to embed_key=X_se: that latent is 2058-dim and genuinely needs a decoder.
        if os.environ.get("STATE_USE_LATENT") == "1":
            p = bo["preds"]
        else:
            p = bo.get("pert_cell_counts_preds")
            if p is None:
                p = bo["preds"]
        p = p.detach().cpu().numpy().astype(np.float32)
        _want = GENE_DIM if GENE_DIM else X.shape[1]
        assert p.shape == (w, _want), f"pred shape {p.shape} != {(w, _want)}"
        out[s:e] = p
    # same clip the CLI applies to gene-space output (_infer.py:147, called at :922-936);
    # raw preds reach ~29 while the data is lognorm 0-8.5
    np.clip(out, 0.0, 14.0, out=out)
    return out


# STATE_NO_RUN=1 loads the model and defines predict() WITHOUT running the pair loop, so the
# rollout driver can import it. Kept as a flag rather than an `if __name__` guard because this
# file is invoked as a script by run_state_infer.sh and must keep doing the work when it is.
if os.environ.get("STATE_NO_RUN") == "1":
    print("STATE_NO_RUN=1: model loaded, predict() available, pair loop skipped", flush=True)
elif SP == "t3b":
    # The SEED is the same balanced 12k E12.5 cells every model is given (all
    # seed_*_tde125_unknown.npz are byte-identical -- verified). The se variant consumes 2058-dim
    # X_se, so it reads the SE-EMBEDDED copy of those same cells, in the same row order, rather
    # than the seed's 1925 genes -- otherwise it dies on the shape and T3/T4 is impossible for it.
    if os.environ.get("STATE_SE_INPUT") == "1":
        import anndata as _ad2
        _sf = f"{SD}/se_eval/_t3b_seed.h5ad"
        _sa = _ad2.read_h5ad(_sf)
        _ref = np.load(T3B_SEED, allow_pickle=True)["seed_expr"].astype(np.float32)
        assert np.allclose(np.asarray(_sa.obsm["X_hvg"], np.float32), _ref, atol=1e-5), \
            f"{_sf} is not the canonical seed in the canonical row order"
        X = np.asarray(_sa.obsm["X_se"], dtype=np.float32)
        _seed_genes = _ref                      # gene-space seed, for the |pred-src| print only
    else:
        X = np.load(T3B_SEED, allow_pickle=True)["seed_expr"].astype(np.float32)
        _seed_genes = X
    P = predict(X, "to_E13.5", "mouse")
    # STATE_PRED_TAG names the file after the MANIFEST arm. T3B_OUT is otherwise a single fixed
    # path, so every STATE arm would overwrite the same file and the scorer (which looks for
    # pred_<arm>_tde125_E13.5_unknown.npy) would never find its own predictions.
    _pt = os.environ.get("STATE_PRED_TAG")
    _t3b = (T3B_OUT.rsplit("/", 1)[0] + f"/pred_{_pt}_tde125_E13.5_unknown.npy") if _pt else T3B_OUT
    np.save(_t3b.replace(".npy", f"{TAG_SUFFIX}.npy") if TAG_SUFFIX else _t3b, P)
    print(f"    -> {_t3b}", flush=True)
    # Compare against the GENE-space source. With SE_INPUT=1, X is the 2058-dim embedding while P
    # is 1925 genes, so |P - X| is a shape error -- and it fires AFTER np.save, so the prediction
    # is already on disk and only the diagnostic dies. Use the gene-space seed for the delta.
    _Xg = _seed_genes if "_seed_genes" in dir() else X
    _d = f"{np.abs(P - _Xg).mean():.4f}" if _Xg.shape == P.shape else "n/a(se-input)"
    print(f"saved T3B {P.shape} |pred-src|={_d} "
          f"%zero={100*(P == 0).mean():.1f}", flush=True)
    raise SystemExit(0)

# STATE_SE_INPUT=1 feeds the model SE-600M embeddings instead of raw expression. The se variant
# consumes 2058-dim X_se, so handing it the zarr's 1925-dim genes dies with
#   RuntimeError: shape '[1, -1, 2058]' is invalid for input of size 492800   (= 256 x 1925)
# The embeddings come from se_eval/*.h5ad, which are the SAME test-zarr source cells in the SAME
# row order (make_se_eval_h5ads.py) -- so STATE-se is scored on the identical cells as every other
# model and row i still descends from source row i. Encoder and decoder are pretrained and FIXED.
SE_IN = os.environ.get("STATE_SE_INPUT") == "1"
SE_EVAL = f"{SD}/se_eval"
PAIRS = MOUSE if SP == "mouse" else ZEBRA
# PER-TARGET CACHE. These jobs run on preemptible queues, and a preempted job restarts its whole
# target loop -- redoing targets whose .npy is already complete. Skip any target already written
# for THIS tag, so a requeue costs only the unfinished remainder. The file must be loadable and
# have the expected row count: a half-written .npy from a kill mid-save must NOT count as done.
# INFER_FORCE=1 recomputes everything.
def _cached(_path, _rows):
    if os.environ.get("INFER_FORCE") == "1" or not os.path.exists(_path):
        return False
    try:
        _a = np.load(_path, mmap_mode="r")
        return _a.ndim == 2 and _a.shape[0] == _rows
    except Exception:
        return False   # truncated/corrupt -> recompute


for tgt, src, *_rest in ([] if os.environ.get("STATE_NO_RUN") == "1" else PAIRS):
    # mouse rows are 2-tuples (src IS the label); zebrafish rows carry the label 3rd.
    _src_lbl = _rest[0] if _rest else src
    if SE_IN:
        import anndata as _ad
        # mouse: src is a stage ("E12.5") -> E12.5_E13.5.h5ad
        # zebrafish: src is ALREADY the full zarr name ("zebrafish_hpf4.3_hpf4.8") -> use it as-is
        _f = f"{SE_EVAL}/{src}_{tgt}.h5ad" if SP == "mouse" else f"{SE_EVAL}/{src}.h5ad"
        _a = _ad.read_h5ad(_f)
        X = np.asarray(_a.obsm["X_se"], dtype=np.float32)     # model input: SE space
        Xg = np.asarray(_a.obsm["X_hvg"], dtype=np.float32)   # gene-space source, for the delta print
    else:
        zp = f"{TZD}/{src}_{tgt}_unknown.zarr" if SP == "mouse" else f"{TZD}/{src}_unknown.zarr"
        X = np.asarray(zarr.open(zp, mode="r")["video"][:, 0, :], dtype=np.float32)
        Xg = X
    _pt0 = os.environ.get("STATE_PRED_TAG")
    _tag0 = (_pt0 if SP == "mouse" else f"{_pt0}_zebra") if _pt0 else None
    if _tag0 and _cached(f"{EP}/pred_{_tag0}{TAG_SUFFIX}_{tgt}_unknown.npy", len(X)):
        print(f"  cached {tgt} -- skipping", flush=True)
        continue
    P = predict(X, f"to_{tgt}", SP, src_stage=_src_lbl)
    # STATE_PRED_TAG lets the eval_pipeline name the output after the MANIFEST arm, so a new
    # checkpoint does not write over the previous model's predictions (and so the scorer's
    # predictions_for() actually finds them). Without it the tag is hardcoded per representation
    # and every STATE run of the same kind collides.
    _pt = os.environ.get("STATE_PRED_TAG")
    if _pt:
        tag = _pt if SP == "mouse" else f"{_pt}_zebra"
    else:
        tag = ("state_seZ_ms" if SP == "mouse" else "state_seZ_ms_zebra") if SE_IN else \
              ("state_alnZ_ms" if SP == "mouse" else "state_alnZ_ms_zebra")
    np.save(f"{EP}/pred_{tag}{TAG_SUFFIX}_{tgt}_unknown.npy", P)
    print(f"saved {tgt} {P.shape} |pred-src|={np.abs(P-Xg).mean():.4f} "
          f"range=[{P.min():.2f},{P.max():.2f}]", flush=True)
print("STATE_ALIGNED_DONE")
