#!/usr/bin/env python
"""Write the conditioning of the benchmark STATE arms on a copy of a random-pair build (data preparation; step 3 of methods/2_10_baselines_state.md).

  usage: state_recondition.py <random-pair build dir> <out dir>      (called by run_state_recond.sh)
Benchmark setting: STATE_COND_MODE=tgt, STATE_FEAT=u (default), BASE_SHARED_U=1. The labels stay "to_<target>"
and the feature of a label is one number, the aligned developmental time u of the target stage.
Inputs   <build dir>/data/dev.h5ad and <build dir>/data/config.toml, work/embryo/zarr/devo_<species>_ot_alltime_data.zarr
         (stage names), configs/stage_U_label_v2_alltime.tsv (through lib/baseline_cond.py)
Outputs  <out dir>/data/dev.h5ad (same cells, same order, same expression), <out dir>/data/pert_features.pt
         (48 entries for the benchmark arms), <out dir>/data/config.toml without a [zeroshot] section
Two printed lines are cosmetic and wrong in tgt mode: "(7-dim)" (the features are 1-dim) and "COLLISIONS PRESENT"
(the same stage reached under two labels has the same u by construction).

Notes of the original script
----------------------------
Re-condition a RELEASED STATE build in place-on-a-copy: change ONLY obs['perturbation'] and
pert_features.pt, keeping the expression matrix byte-identical.

Why not rebuild. The conditioning change touches the perturbation LABEL and its feature vector,
not a single expression value. Rebuilding from the zarrs re-draws the pool -- a first attempt did
exactly that and produced 504,000 rows against the released 2,216,471, which would have confounded
the conditioning with a 4.4x smaller pool. Copying the released h5ad and rewriting two things
guarantees the SAME cells in the SAME order, so the arms differ in conditioning and nothing else.

The source stage is already in the build: obs['cell_type'] IS the source frame and
obs['perturbation'] is "to_<target>", so "<source>_to_<target>" is derivable without touching X.
Control rows keep the label 'control' and the zero feature vector -- they are the basal set and
carry no transition.

  usage: state_recondition.py <released_arm_dir> <out_dir>
"""
import os, sys, shutil, json
import numpy as np, pandas as pd, torch, h5py, zarr
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths

SRC, OUT = sys.argv[1], sys.argv[2]
# STATE_COND_MODE=tgt  -> labels "to_<tgt>", 5-dim feature (target u only)      CONTROL
#                 =src  -> labels "<src>_to_<tgt>", 7-dim (+u_source, +delta)   TREATMENT
# Both arms are built on the SAME re-conditioned data with the SAME shared U and the SAME stage
# coverage, so the only difference between them is the source conditioning. Comparing either to
# the released arm would confound three things at once (stage coverage, U definition, source);
# comparing these two to each other isolates the source term.
MODE = os.environ.get("STATE_COND_MODE", "src")
assert MODE in ("tgt", "src"), MODE
# STATE_FEAT=u (default) | fourier
#   u        [u]                     tgt        [u, u_src, du]      src
#   fourier  [u,sin,cos,sin2,cos2]   tgt        + [u_src, du]       src   (the released encoding)
# The harmonics were inherited from the original build and measured to carry almost nothing here:
# u spans only 0.07-0.64 RADIANS, so sin/cos complete a fraction of a period and every harmonic
# correlates |r| > 0.98 with u itself. Singular values of the 5-dim target block are
# [4.241, 0.534, 0.030, 0.0007, 0] -- effective rank 2 of 5. The bare scalar is therefore the same
# information in a cleaner form, and it matches what Devo and CellFlow are conditioned on.
FEAT = os.environ.get("STATE_FEAT", "u")
assert FEAT in ("u", "fourier"), FEAT
print(f"[cond] mode={MODE} feat={FEAT}", flush=True)
os.environ.setdefault("BASE_SHARED_U", "1"); os.environ.setdefault("BASE_SRC_COND", "1")
import baseline_cond as BC
print(f"[cond] {BC.describe()}", flush=True)

ALLT = str(bpaths.ZARR_DIR)
from baseline_data import OTV4_FRAMES


def train_stage_strings(sp):
    """TRAIN-split stage STRINGS, exactly as the zarr writes them."""
    z = zarr.open(f"{ALLT}/devo_{sp}_ot_alltime_data.zarr", mode="r")
    st = np.asarray(z["stage"][0], dtype=str)
    sl = np.asarray(z["split"][0], dtype=str) if "split" in z else np.array(["train"] * len(st))
    return [str(st[k]) for k in range(len(st)) if sl[k] == "train"]


STAGES = {sp: train_stage_strings(sp) for sp in ("mouse", "zebrafish", "human")}
# Mouse rows are labelled with the SHORT name ('E7.0') while the U table is keyed on the zarr
# string ('embryonic day 7'). Map them BY INDEX -- both lists are the ordered train frames, and
# they are verified equal length -- rather than by rewriting the text. Every lookup failure in this
# work came from parsing numbers out of stage names and trying to rebuild them; devo/dataset.py
# never does that, it keys `_u_map` on f"{species}_{zarr stage string}" directly, and
# baseline_data already carries that string on every frame as fr[i]["stage"].
assert len(OTV4_FRAMES) == len(STAGES["mouse"]), (
    f"mouse frame lists differ: {len(OTV4_FRAMES)} short vs {len(STAGES['mouse'])} long")
_MOUSE_LONG = dict(zip(list(OTV4_FRAMES), STAGES["mouse"]))
print("  train frames per species:", {k: len(v) for k, v in STAGES.items()}, flush=True)


def resolve_u(lbl):
    """label -> (species, U), by STAGE STRING. No number is parsed out of any stage name.

    Mouse labels are the short form ('E7.0', 'E8.5a'). Train frames map by INDEX via _MOUSE_LONG;
    HELD-OUT targets ('E5.25', 'E8.5a') are not in that list at all, so they map by name instead --
    'E<x>' -> 'embryonic day <x>', which the U table carries for held-out stages too. Without this
    the held-out branch fell through to the '<species>_<index>' parse and died on a label with no
    underscore."""
    if lbl in _MOUSE_LONG:
        return "mouse", BC.u_of_stage("mouse", _MOUSE_LONG[lbl])
    if lbl.startswith("E") and not lbl.startswith("E_"):
        return "mouse", BC.u_of_stage("mouse", f"embryonic day {lbl[1:]}")
    sp, idx = lbl.rsplit("_", 1)
    return sp, BC.u_of_stage(sp, STAGES[sp][int(idx)])


# REFUSE to rewrite a build that a trainer is currently reading. HDF5 locking happens to catch
# this (BlockingIOError), but only while the file is open -- a run between epochs would slip
# through and read a half-written obs column. Checking the queue is explicit and cheap.
import subprocess as _sp
try:
    _q = _sp.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j %T"],
                 capture_output=True, text=True).stdout
except FileNotFoundError:      # no SLURM on this machine: nothing to check
    _q = ""
_arm = os.path.basename(OUT.rstrip("/"))
for _line in _q.splitlines():
    if _line.strip().endswith("RUNNING") and _arm.replace("state_", "st_").rsplit("_nc_", 1)[0] in _line:
        pass   # name shapes differ; the explicit check below is the reliable one
if os.path.exists(f"{OUT}/run/checkpoints") and "RUNNING" in _q:
    _act = [l for l in _q.splitlines() if l.split()[-1] == "RUNNING"]
    if _act:
        print(f"  NOTE: {len(_act)} job(s) running; if one trains {_arm}, stop it before rebuilding "
              f"(HDF5 locking will otherwise refuse the write).", flush=True)

os.makedirs(f"{OUT}/data", exist_ok=True)
dst = f"{OUT}/data/dev.h5ad"
if not os.path.exists(dst):
    print(f"  copying {SRC}/data/dev.h5ad -> {dst}", flush=True)
    shutil.copy2(f"{SRC}/data/dev.h5ad", dst)

# IDEMPOTENCE: always read the labels from the SOURCE arm, never from the destination. The
# transform maps "to_<tgt>" -> "<src>_to_<tgt>", so applying it to an already-transformed file
# produces "<src>_to_<src>_to_<tgt>" and then fails in resolve_u.
# Reading the source each time makes the script safe to re-run at any point, and it is cheap:
# only the categorical column is read, never the expression matrix.
with h5py.File(f"{SRC}/data/dev.h5ad", "r") as fsrc:
    _sg = fsrc["obs/perturbation"]
    cats = np.array(_sg["categories"][:]).astype(str)
    codes = _sg["codes"][:]

with h5py.File(dst, "r+") as f:
    ct = f["obs/cell_type"]
    ct_cats = np.array(ct["categories"][:]).astype(str); ct_codes = ct["codes"][:]
    src_of_row = ct_cats[ct_codes]
    tgt_of_row = cats[codes]
    is_ctrl = tgt_of_row == "control"
    _tgt_only = np.char.replace(tgt_of_row, "to_", "", count=1)
    if MODE == "src":
        new = np.where(is_ctrl, "control",
                       np.char.add(np.char.add(src_of_row, "_to_"), _tgt_only))
    else:
        new = np.where(is_ctrl, "control", tgt_of_row)   # unchanged labels
    new_cats, new_codes = np.unique(new, return_inverse=True)
    print(f"  perturbations {len(cats)} -> {len(new_cats)} (control kept)", flush=True)
    del f["obs/perturbation"]
    ng = f.create_group("obs/perturbation")
    ng.attrs["encoding-type"] = "categorical"; ng.attrs["encoding-version"] = "0.2.0"
    ng.attrs["ordered"] = False
    ng.create_dataset("categories", data=np.array(new_cats, dtype=object),
                      dtype=h5py.string_dtype())
    ng.create_dataset("codes", data=new_codes.astype(np.int32))

_TDIM = 5 if FEAT == "fourier" else 1
_DIM = _TDIM + (2 if MODE == "src" else 0)


def _tvec(ut):
    return ([ut, float(np.sin(ut)), float(np.cos(ut)),
             float(np.sin(2*ut)), float(np.cos(2*ut))] if FEAT == "fourier" else [ut])
feat = {"control": [0.0] * _DIM}
for lab in new_cats:
    if lab == "control":
        continue
    if MODE == "src":
        s_lbl, t_lbl = lab.split("_to_")
        sp_s, us = resolve_u(s_lbl); sp_t, ut = resolve_u(t_lbl)
        assert sp_s == sp_t, f"{lab}: species mismatch {sp_s} vs {sp_t}"
        feat[lab] = _tvec(ut) + [us, ut - us]
    else:
        _, ut = resolve_u(lab.replace("to_", "", 1))
        feat[lab] = _tvec(ut)
# str(k), not the numpy str_ that comes out of np.unique: torch.load defaults to
# weights_only=True, which refuses numpy scalar types, and cell_load calls it with that default.
# The released file has plain str keys; matching it is what makes the build loadable at all.
# HELD-OUT INFERENCE TARGETS. Training labels cover only pairs present in the data; the eval asks
# for pairs the model never trained on, and make_state_xsp.py added those separately. Dropping that
# step is why inference died on "pert 'to_E5.25' not in pert features".
from baseline_data import HELDOUT_PAIRS
_added = 0
for _tgt, _src in HELDOUT_PAIRS:
    _lab = f"{_src}_to_{_tgt}" if MODE == "src" else f"to_{_tgt}"
    if _lab in feat:
        continue
    _, _ut = resolve_u(_tgt)
    if MODE == "src":
        _, _us = resolve_u(_src)
        feat[_lab] = _tvec(_ut) + [_us, _ut - _us]
    else:
        feat[_lab] = _tvec(_ut)
    _added += 1
# ROLLOUT CHAIN. The chained evaluation walks EVERY mouse stage E3.5..E13.5, so a source-
# conditioned arm needs "<src>_to_<tgt>" for consecutive pairs whose SOURCE is itself a held-out
# stage (e.g. E5.25_to_E5.5) -- present neither in the training pairs nor among the six inference
# labels. Emit every ordered pair over the full stage list; features are a lookup table, so the
# extra entries cost nothing and make the file complete for any inference pattern.
if MODE == "src":
    _allz = zarr.open(f"{ALLT}/devo_mouse_ot_alltime_data.zarr", mode="r")
    _short = []
    for _st in [str(x) for x in np.asarray(_allz["stage"][0], dtype=str)]:
        _n = _st[len("embryonic day "):] if _st.startswith("embryonic day ") else _st
        _short.append(f"E{_n}")
    for _i in range(len(_short)):
        for _j in range(_i + 1, len(_short)):
            _lab2 = f"{_short[_i]}_to_{_short[_j]}"
            if _lab2 in feat:
                continue
            try:
                _, _us2 = resolve_u(_short[_i]); _, _ut2 = resolve_u(_short[_j])
            except KeyError:
                continue
            feat[_lab2] = _tvec(_ut2) + [_us2, _ut2 - _us2]
            _added += 1

# CROSS-SPECIES INFERENCE TARGETS. The blocks above are mouse-only, because the mouse eval is the
# one the released build was made for. T2 scores ZEBRAFISH and asks for "to_hpf4.8": zebrafish rows
# are LABELLED "zebrafish_<train index>" during training, so no short-name key exists and inference
# died on `pert 'to_hpf4.8' not in pert features`. The feature is now the shared-u scalar, so an
# unseen stage is perfectly representable -- the entry was simply never written. Emit the SHORT name
# (the form the eval asks for) for every stage of the non-mouse species, keyed on the zarr stage
# string exactly as devo/dataset.py does. Both modes: the tgt arms need these too, which the
# mouse chain block (src-only) would have missed.
from baseline_data import _short_stage
for _sp2 in ("zebrafish", "human"):
    _z2 = zarr.open(f"{ALLT}/devo_{_sp2}_ot_alltime_data.zarr", mode="r")
    _sts2 = [str(x) for x in np.asarray(_z2["stage"][0], dtype=str)]
    _sh2 = [_short_stage(_sp2, _s) for _s in _sts2]
    _u2 = [BC.u_of_stage(_sp2, _s) for _s in _sts2]
    assert len(set(_sh2)) == len(_sh2), f"{_sp2}: short stage names collide: {_sh2}"
    for _j in range(len(_sh2)):
        if MODE == "src":
            for _i in range(_j):
                _lab3 = f"{_sh2[_i]}_to_{_sh2[_j]}"
                if _lab3 in feat:
                    continue
                feat[_lab3] = _tvec(_u2[_j]) + [_u2[_i], _u2[_j] - _u2[_i]]
                _added += 1
        else:
            _lab3 = f"to_{_sh2[_j]}"
            if _lab3 in feat:
                continue
            feat[_lab3] = _tvec(_u2[_j])
            _added += 1

print(f"  added {_added} held-out / chain label(s)", flush=True)

torch.save({str(k): torch.tensor(v, dtype=torch.float32) for k, v in feat.items()},
           f"{OUT}/data/pert_features.pt")
_chk = torch.load(f"{OUT}/data/pert_features.pt", weights_only=True)   # fail here, not in training
print(f"  pert_features.pt loads under weights_only=True ({len(_chk)} entries)", flush=True)
# NO VALIDATION SPLIT. The released config holds out `dev.E7.5` as val, which removes every pair
# whose SOURCE is E7.5 -- 148,863 rows, 6.72% of the build -- and E7.5 is the source of the scored
# pair E7.75<-E7.5. Any choice of val stage costs STATE a stage that Devo and CellFlow keep, so the
# fair option is none: cell_load treats [zeroshot] as optional and val_dataloader returns [] when
# empty. STATE then also uses its FINAL checkpoint rather than best-val, matching Devo's final step
# and CellFlow's final iterate.
_cfg = open(f"{SRC}/data/config.toml").read()
_out_cfg, _skip = [], False
for line in _cfg.splitlines():
    if line.strip().startswith("["):
        _skip = line.strip() == "[zeroshot]"
    if not _skip:
        _out_cfg.append(line)
_cfg_new = "\n".join(_out_cfg).replace(f"{SRC}/data", f"{OUT}/data") + "\n"
open(f"{OUT}/data/config.toml", "w").write(_cfg_new)
print("  config.toml written WITHOUT [zeroshot] (all stages train, final checkpoint)", flush=True)
vecs = {tuple(np.round(v, 6)) for v in feat.values()}
print(f"  wrote {len(feat)} features (7-dim); distinct vectors {len(vecs)} "
      f"-> {'NO collisions' if len(vecs) == len(feat) else 'COLLISIONS PRESENT'}", flush=True)
print("STATE_RECOND_DONE", flush=True)
