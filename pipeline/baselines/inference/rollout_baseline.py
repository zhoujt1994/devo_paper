"""Chained rollout of a CellFlow or STATE model: the generated cells of one step are the source of the next step.

Protocol, the same as the rollout of Devo, so that the numbers are comparable:
  - the start is frame 0 of the rollout zarr that Devo uses (real cells of the first stage)
  - the source of step i+1 is the prediction of the model at step i
  - one file is written per target stage
CellFlow: each step is clamped to [0, 14] before it is fed back and saved (ROLL_NO_CLAMP=1 switches the clamp off).
STATE-embed takes the SE-600M embedding (2,058 values) as input and emits 1,925 genes, so each prediction is embedded
again with the frozen SE-600M encoder before the next step.

Usage   python rollout_baseline.py <tag> <mouse|zebrafish>
          CellFlow tag: cf_<space>_aln<u|cond>_s<seed>_it<N>   (benchmark: cf_{gene,pca,vae}_alnu_s{0,1,2}_it180000)
          STATE tag:    the run name                           (launched by inference/run_state_rollout.sh)
Env     ROLL_FAMILY        cellflow | state (default: cellflow if the tag starts with cf_ or cellflow, otherwise state)
        CellFlow: CF_CKPT (default: derived from the tag, work/baselines/checkpoints/cellflow_<space>_abl_aln_<arm>_s<seed>/
                  checkpoint/sweep/), CF_BASIS / CF_VAEPARAMS (default: the files of the same training run),
                  CF_NO_CLIP=1, BASE_SHARED_U=1, BASE_SRC_COND=0 (benchmark settings), CF_MAX_STEPS (default 4096)
        STATE:    EMBED_KEY (X_hvg | X_se), STATE_MD, STATE_CKPT, STATE_PERT_FEATURES, STATE_SE600M, STATE_BIN
                  (all set by run_state_rollout.sh); SE_INPROC=1 keeps one encoder in memory (the benchmark used 0)
        LONGJUMP=1         one step from the seed cells to the LAST stage instead of the chain (optional; not read by the benchmark tables)
        ROLL_TAG_SUFFIX    suffix of the output tag, to write next to existing files
Inputs  work/embryo/scores/ref/test_zarrs_rollout/rollout_E3.5_to_E13.5_unknown.zarr (mouse, 19 stages),
        zebrafish_rollout_hpf3.3_to_hpf24_unknown.zarr (zebrafish, 15 stages); the checkpoint
Outputs work/baselines/predictions/<cellflow|state>/pred_<tag>_rollout_<stage>_unknown.npy            (mouse, 18 files)
        work/baselines/predictions/<cellflow|state>/pred_<tag>_zebra_rollout_<stage>_unknown.npy      (zebrafish, 14 files)
        LONGJUMP=1: work/baselines/predictions/<cellflow|state>/longjump/pred_<tag>_1step_<last stage>_unknown.npy
Step    3 of methods/2_09_baselines_cellflow.md (CellFlow) and step 7 of methods/2_10_baselines_state.md (STATE).
"""
import os
import sys

import re
from pathlib import Path

import numpy as np
import zarr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lib"))
import bpaths

RZ = str(bpaths.TEST_ZARR_ROLL)
MODEL, SPECIES = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "mouse")
ZP = (f"{RZ}/rollout_E3.5_to_E13.5_unknown.zarr" if SPECIES == "mouse"
      else f"{RZ}/zebrafish_rollout_hpf3.3_to_hpf24_unknown.zarr")



def short(species, s):
    """Zarr stage label -> the SHORT name. NB the zarr writes 'embryonic day 7' / 'embryonic day 8'
    while the training data used E7.0 / E8.0, so a naive parse yields 'to_E7', which is not in the
    pert feature table and kills the chain six steps in."""
    import re
    t = re.search(r"([\d.]+[a-z]?)$", s).group(1)
    sh = ("E" if species == "mouse" else "hpf") + t
    return {"E7": "E7.0", "E8": "E8.0"}.get(sh, sh)


def stage_time(sh):
    import re
    return float(re.search(r"([\d.]+)", sh).group(1))


z = zarr.open(ZP, mode="r")
stages = [short(SPECIES, s.decode() if isinstance(s, bytes) else s)
          for s in np.asarray(z["stage"][0])]
X0 = np.asarray(z["video"][:, 0, :], dtype=np.float32)      # REAL cells, same as Devo's step 0
print(f"{MODEL} | {SPECIES} | {len(stages)} stages {stages[0]}..{stages[-1]} | seed {X0.shape}",
      flush=True)

# Family of the model: named by ROLL_FAMILY, otherwise taken from the tag.
_SE_INF = None
fam = os.environ.get("ROLL_FAMILY") or ("cellflow" if MODEL.startswith(("cf_", "cellflow")) else "state")
EVALP = str(bpaths.pred_dir(fam))
X = X0.copy()

if fam == "cellflow":
    import anndata as ad
    import pandas as pd
    import cellflow
    # Checkpoint from the tag (or CF_CKPT): cf_<space>_aln<arm>_s<seed>_it<N> is the checkpoint at N iterations of the
    # training run cellflow_<space>_abl_aln_<arm>_s<seed>.
    _m = re.fullmatch(r"cf_(gene|pca|vae)_aln(u|cond)_s(\d+)_it(\d+)", MODEL)
    if os.environ.get("CF_CKPT"):
        ck = os.environ["CF_CKPT"]
        space = os.environ.get("CF_SPACE") or (_m.group(1) if _m else
                                               ("gene" if "gene" in MODEL else ("pca" if "pca" in MODEL else "vae")))
    else:
        assert _m, f"tag {MODEL} is not of the form cf_<space>_aln<arm>_s<seed>_it<N>; set CF_CKPT and CF_SPACE"
        space = _m.group(1)
        _pfx = f"cf_{space}_abl_aln_{_m.group(2)}_s{_m.group(3)}"
        ck = str(bpaths.CKPT / f"cellflow_{space}_abl_aln_{_m.group(2)}_s{_m.group(3)}" / "checkpoint" / "sweep"
                 / f"{_pfx}_it{_m.group(4)}_CellFlow.pkl")
    assert os.path.exists(ck), f"checkpoint missing: {ck}"
    # the latent projection must come from the same training run as the checkpoint
    _base = os.path.basename(ck).replace("_CellFlow.pkl", "")
    import re as _re
    _base = _re.sub(r"_it\d+$", "", _base)
    _cdir = os.path.dirname(os.path.dirname(ck))
    os.environ.setdefault("CF_BASIS", f"{_cdir}/{_base}_PCABASIS.pkl")
    os.environ.setdefault("CF_VAEPARAMS", f"{_cdir}/{_base}_VAEPARAMS.pkl")
    from cf_projection import _projection as _proj2
    enc, dec, rep = _proj2(space)
    cf = cellflow.model.CellFlow.load(ck)
    print(f"  loaded {os.path.basename(ck)}", flush=True)

    def step(Xg, tgt, src=None):
        # `src` is the previous stage of the chain; a model conditioned on the source (BASE_SRC_COND=1) needs it.
        # The condition comes from baseline_cond, the module that training uses.
        import baseline_cond as _BC
        tn = _BC.u_of(SPECIES, stage_time(tgt))
        Zin = enc(Xg)
        a = ad.AnnData(X=Zin, obs=pd.DataFrame(
            {"control": True, "target_time": np.float32(tn),
             **({"source_time": np.float32(_BC.u_of(SPECIES, stage_time(src))),
                 "delta_time": np.float32(tn - _BC.u_of(SPECIES, stage_time(src)))}
                if (os.environ.get("BASE_SRC_COND", "0").strip() == "1" and src) else {}),
             "sp_mouse": np.float32(SPECIES == "mouse"),
             "sp_zebra": np.float32(SPECIES == "zebrafish"),
             "sp_human": np.float32(0.0),
             "species": SPECIES, "split": f"{SPECIES}_0"},
            index=[str(i) for i in range(len(Zin))]))
        if rep != "X":
            a.obsm[rep] = Zin
        P = next(iter(cf.predict(a, sample_rep=rep, covariate_data=a.obs,
                                 max_steps=int(os.environ.get("CF_MAX_STEPS", 4096)), throw=True).values())).astype(np.float32)
        return dec(P)
else:
    # STATE_MD, STATE_CKPT, STATE_PERT_FEATURES and EMBED_KEY are set by run_state_rollout.sh.
    # The SE-600M input is a property of the model (its embed key), not of its name.
    SE_IN = os.environ.get("EMBED_KEY", "X_hvg") == "X_se"
    print(f"  embed_key={os.environ.get('EMBED_KEY', 'X_hvg')} -> SE_IN={SE_IN}", flush=True)
    os.environ["STATE_SE_INPUT"] = "1" if SE_IN else "0"
    os.environ["STATE_USE_LATENT"] = "0" if SE_IN else "1"
    os.environ["STATE_NO_RUN"] = "1"          # load the model, skip its pair loop
    import runpy
    # state_aligned_infer.py reads its species from sys.argv[1]; under runpy that would be the argv of this script.
    _argv = sys.argv[:]
    sys.argv = ["state_aligned_infer.py", SPECIES]
    g = runpy.run_path(str(HERE / "state_aligned_infer.py"))
    sys.argv = _argv

    # The perturbation features are encodings of the developmental time, so the feature of a chain stage that the
    # feature file does not hold can be computed. On zebrafish the training stages are stored by frame index and the
    # held-out targets by stage name; a rollout passes through both.
    _pm = g["pert_map"]
    # Only the features that the file of the model does not hold are computed, in the encoding of that file (the width
    # is taken from the file) and on the coordinate of baseline_cond.
    import baseline_cond as _BC2
    _w = len(next(iter(_pm.values())))
    _fourier = _w in (5, 7)
    def _tfeat(u):
        v = ([u, np.sin(u), np.cos(u), np.sin(2*u), np.cos(2*u)] if _fourier else [u])
        return np.array(v, dtype=np.float32)
    _added = []
    for _i2, _s in enumerate(stages[1:]):
        _src2 = short(SPECIES, stages[_i2])
        # prefer the pair-keyed label when the file uses that convention
        if f"{_src2}_to_{_s}" in _pm or f"to_{_s}" in _pm:
            continue
        _ut2 = _BC2.u_of(SPECIES, stage_time(_s))
        if _w in (3, 7):                      # source-conditioned: append u_src and delta
            _us2 = _BC2.u_of(SPECIES, stage_time(_src2))
            _pm[f"{_src2}_to_{_s}"] = np.concatenate([_tfeat(_ut2), [_us2, _ut2 - _us2]]).astype(np.float32)
            _added.append(f"{_src2}_to_{_s}")
        else:
            _pm[f"to_{_s}"] = _tfeat(_ut2)
            _added.append(f"to_{_s}")
    if _added:
        print(f"  computed {len(_added)} missing pert features: {_added[:6]}"
              f"{' ...' if len(_added) > 6 else ''}", flush=True)
    predict = g["predict"]

    if SE_IN:
        # se consumes 2058-dim X_se but EMITS 1925 genes, so its output is not in its input space.
        # Re-embed each step through the FROZEN SE encoder before feeding it back.
        import anndata as ad, pandas as pd, subprocess, tempfile
        import atlas_io as AC   # for the gene symbols that SE-600M needs in var
        VN = np.asarray(AC.load_real("E13.5", "mouse")[2], dtype=str)
        SE = os.environ["STATE_SE600M"]                    # folder of the SE-600M checkpoint
        _SB = os.environ.get("STATE_BIN", "")
        _STATE_CLI = os.path.join(_SB, "state") if _SB else "state"
        _STATE_PY = os.path.join(_SB, "python") if _SB else sys.executable

        # Measured cost (2,500 cells): loading SE-600M 208 s, encoding 16 s, h5ad write and read about 20 s. The default
        # path starts `state emb transform` in a subprocess at every step, so the load is paid at each of the 18 steps
        # (about 73 min per rollout). SE_INPROC=1 keeps one encoder in memory. The benchmark predictions were made
        # with the default (subprocess) path.
        def _tmpdir():
            d = bpaths.BL / "logs"
            d.mkdir(parents=True, exist_ok=True)
            return str(d)

        def _inproc_embed(Xg):
            global _SE_INF
            f = tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False,
                                            dir=_tmpdir()).name
            a = ad.AnnData(X=np.clip(np.expm1(Xg), 0, None).astype(np.float32),
                           obs=pd.DataFrame({"cell_type": ["x"] * len(Xg)},
                                            index=[str(i) for i in range(len(Xg))]))
            a.obsm["X_hvg"] = Xg
            a.var.index = pd.Index([str(g) for g in VN]).astype(object)
            a.var["gene_name"] = [str(g) for g in VN]
            a.write_h5ad(f)
            fo = f.replace(".h5ad", "_emb.h5ad")
            _SE_INF.encode_adata(input_adata_path=f, output_adata_path=fo,
                                 emb_key="X_se", batch_size=128)
            E = np.asarray(ad.read_h5ad(fo).obsm["X_se"], dtype=np.float32)
            os.unlink(f)
            if os.path.exists(fo):
                os.unlink(fo)
            return E

        def se_embed(Xg):
            if os.environ.get("SE_INPROC", "0").strip() == "1":
                global _SE_INF
                if _SE_INF is None:
                    import torch as _t
                    from state.emb.inference import Inference as _Inf
                    _SE_INF = _Inf(protein_embeds=_t.load(f"{SE}/protein_embeddings.pt",
                                                          weights_only=False))
                    _SE_INF.load_model(f"{SE}/se600m_epoch15.ckpt")
                    print("  [SE_INPROC] encoder resident", flush=True)
                return _inproc_embed(Xg)
            f = tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False).name
            a = ad.AnnData(X=np.clip(np.expm1(Xg), 0, None).astype(np.float32),
                           obs=pd.DataFrame({"cell_type": ["x"] * len(Xg),
                                             "perturbation": ["to_x"] * len(Xg),
                                             "batch": [SPECIES] * len(Xg)},
                                            index=[str(i) for i in range(len(Xg))]))
            a.obsm["X_hvg"] = Xg
            a.var.index = pd.Index([str(g) for g in VN]).astype(object)
            a.var["gene_name"] = [str(g) for g in VN]
            a.write_h5ad(f)
            subprocess.run([_STATE_CLI, "emb", "transform", "--model-folder", SE,
                            "--checkpoint", f"{SE}/se600m_epoch15.ckpt", "--input", f,
                            "--output", f, "--embed-key", "X_se",
                            "--protein-embeddings", f"{SE}/protein_embeddings.pt",
                            "--batch-size", "128"], check=True, capture_output=True)
            subprocess.run([_STATE_PY, str(HERE.parent / "data_prep" / "fix_var_index.py"), f],
                           check=True, capture_output=True)
            E = np.asarray(ad.read_h5ad(f).obsm["X_se"], dtype=np.float32)
            os.unlink(f)
            return E

        # src_stage: for a chained rollout the SOURCE of each step is the PREVIOUS stage. Arms
        # conditioned on the source use "<src>_to_<tgt>" labels, and state_aligned_infer resolves
        # whichever form its feature file holds -- so a target-only arm is unaffected.
        def step(Xg, tgt, src=None):
            return predict(se_embed(Xg), f"to_{tgt}", SPECIES, src_stage=src)
    else:
        def step(Xg, tgt, src=None):
            return predict(Xg, f"to_{tgt}", SPECIES, src_stage=src)

# LONGJUMP=1: one step from the seed cells of the chain (frame 0) to the LAST stage, with the same step() and condition as the
# rollout. Not clamped, like the one-step predictions. The file goes to the longjump/ folder and the script exits before the
# rollout loop, so no rollout file is touched.
if os.environ.get("LONGJUMP") == "1":
    _P = step(X0.copy(), stages[-1], src=short(SPECIES, stages[0]))
    _out = str(bpaths.pred_dir(fam, "longjump") / f"pred_{MODEL}_1step_{stages[-1]}_unknown.npy")
    np.save(_out, np.asarray(_P, dtype=np.float32))
    print(f"LONGJUMP {stages[0]} -> {stages[-1]} {np.asarray(_P).shape} |pred-seed|={np.abs(np.asarray(_P) - X0).mean():.4f} -> {_out}", flush=True)
    sys.exit(0)
for i, tgt in enumerate(stages[1:]):
    X = step(X, tgt, src=short(SPECIES, stages[i]))
    # Each step is clamped to the range of log-normalised expression, [0, 14], before it is fed back and saved. CellFlow
    # emits negative values, and without the clamp they compound along the chain.
    # ROLL_NO_CLAMP=1 chains without the clamp (diagnostic; the benchmark predictions are clamped).
    if os.environ.get("ROLL_NO_CLAMP") != "1":
        X = np.clip(X, 0.0, 14.0)
    # File names follow the convention of Devo, which the scorers read:
    #   mouse      pred_<model>_rollout_<stage>_unknown.npy
    #   zebrafish  pred_<model>_zebra_rollout_<stage>_unknown.npy
    # ROLL_TAG_SUFFIX writes next to existing predictions instead of over them.
    _nm = (MODEL if SPECIES == "mouse" else f"{MODEL}_zebra") + os.environ.get("ROLL_TAG_SUFFIX", "")
    out = f"{EVALP}/pred_{_nm}_rollout_{tgt}_unknown.npy"
    np.save(out, X.astype(np.float32))
    print(f"  step {i+1:2d} -> {tgt:8s} {X.shape} |pred-seed|={np.abs(X - X0).mean():.4f} "
          f"range=[{X.min():.2f},{X.max():.2f}]", flush=True)
# Completeness check: the chain writes one file per stage, so a job that stops early leaves a partial set.
# The first stage is the seed (real cells) and every later stage is predicted: 18 files for mouse, 14 for zebrafish.
_expect = [t for t in stages[1:]]
_missing = [t for t in _expect
            if not os.path.exists(f"{EVALP}/pred_{_nm}_rollout_{t}_unknown.npy")]
if _missing:
    print(f"FATAL: rollout wrote {len(_expect) - len(_missing)}/{len(_expect)} stages for "
          f"{MODEL} ({SPECIES}); missing: {_missing}", flush=True)
    sys.exit(1)
print(f"  chain complete: {len(_expect)}/{len(_expect)} stages", flush=True)
print("ROLLOUT_DONE", MODEL, SPECIES)
# Solver limit (CellFlow): `predict` runs with CF_MAX_STEPS (default 4096) and throw=True, so that an unfinished solve raises.
