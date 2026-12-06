#!/usr/bin/env python
"""Tasks 5 and 6: cell type transition matrices of every model and their agreement with the optimal-transport coupling
(step 1 of methods/2_15_celltype_transitions.md one-step, step 2 of methods/2_15_celltype_transitions.md rollout).

For every held-out stage pair of one species the script builds
  OT      crosstab(source cell type, target cell type) of the training trajectories in the all-timepoint zarr (the reference);
  model   crosstab(cell type of the source cell, cell type assigned to the generated cell), joined by row index.
The assigned cell type of a generated cell is the 15-nearest-neighbour vote in the PCA space of the real target cells
(analyze_comprehensive.knn_ct_assign_cached); the labels are shared with Tasks 1 and 2 through ct_label_cache.
Both axes use the full annotation vocabulary of the stage. Scores per (model, pair): row_r = Pearson r between the
row-normalised model row and OT row, clipped at 0, weighted by the real OT mass of the row (a row that the model left empty
scores 0); top1 = weighted share of rows with the same most frequent target type; cov_mass and r_on_cov with
row_r = cov_mass * r_on_cov.

One-step mode (default): the source cell type is the real cell type of the source cells of the evaluation zarr.
Rollout mode (CTMAP_GENSRC=1 with CTMAP_OUT_SUFFIX=_rollout): the source cell type is the cell type assigned to the model's own
generated cells at the source stage; these labels are only read from ct_label_cache, so the rollout scoring of Tasks 1 and 2
has to run first.

Usage:   CTMAP_EXTRA="alias=prediction_tag,..." python compute_ct_transition.py mouse|zebrafish
Environment (the launcher run_t56.sh sets the values of the paper):
  CTMAP_EXTRA        models to score, "alias=prediction_tag" separated by commas (from `manifest.py --ctmap_extra`)
  CTMAP_GENSRC       1 = rollout mode
  CTMAP_OUT_SUFFIX   suffix of the output names (_rollout for the rollout tables)
  CTMAP_FORCE        set to recompute rows that are already in the output table
Inputs:  eval_paths.ZARR/devo_<species>_ot_alltime_data.zarr, eval_paths.TEST_ZARRS/<pair>_unknown.zarr,
         eval_paths.PRED_ALL/pred_<tag>_<stage>_unknown.npy (and srcct_<tag>_<stage>_unknown.npy when a method records the
         source cell type of each row), eval_paths.CT_PCA_CACHE, eval_paths.CT_LABEL_CACHE,
         eval_paths.ATLAS/<species>_data/seurat_object_<stage>_processed.h5ad
Outputs: eval_paths.T56/ct_matrices<suffix>_<species>.npz, eval_paths.T56/ct_alignment<suffix>_<species>.csv
"""
import os, sys, csv
from pathlib import Path
import numpy as np, zarr

_SC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SC))
sys.path.insert(0, str(_SC / "t12"))
sys.path.insert(0, str(_SC.parent / "inference"))
import eval_paths as P                     # noqa: E402
import analyze_comprehensive as AC         # noqa: E402
import ct_label_cache as _CTLC             # noqa: E402

SP = sys.argv[1] if len(sys.argv)>1 else "mouse"
ALLTIME=f"{P.ZARR}/devo_{SP}_ot_alltime_data.zarr"
TZD=str(P.TEST_ZARRS); PREDS=str(P.PRED_ALL)
# z-score -> PCA basis and neighbour index of the real target cells; the same files as in Tasks 1 and 2, so that a generated cell
# carries the same label in both.
PCACHE=str(P.CT_PCA_CACHE)
OUTDIR=str(P.mkdir(P.T56))
def dec(a): return np.array([x.decode() if isinstance(x,(bytes,np.bytes_)) else str(x) for x in a])
def nstage(s):
    s=s.replace("embryonic day ","E").replace("hours postfertilization ","hpf").strip()
    return {"E7":"E7.0","E8":"E8.0","E8.5":"E8.5a"}.get(s,s)
Z=zarr.open(ALLTIME,mode="r"); _r0=dec(Z["stage"][0,:]); FRAME={nstage(s):i for i,s in enumerate(_r0)}
_sp=[ (dec(Z["split"][0,:])[i]) for i in range(len(_r0))]
HELD=[nstage(_r0[i]) for i in range(len(_r0)) if _sp[i]=="heldout"]
ZCT=Z["real_cell_type"]
_VOCAB = {}
def raw_ct_vocab(stage):
    """Every cell type annotated at this stage, read from the categories of the annotation column of the processed atlas.

    The matrix axes span the full annotation vocabulary, so that a generated cell assigned to a type that is absent from the
    zarr is counted and not dropped. Only /obs/<col>/categories is read.
    """
    if stage in _VOCAB:
        return _VOCAB[stage]
    import h5py
    base = f"{P.ATLAS}/{SP}_data"
    out = None
    for f in (f"{base}/seurat_object_{stage}_processed.h5ad",):
        if not os.path.exists(f):
            continue
        try:
            with h5py.File(f, "r") as h:
                for col in ("cell_type", "celltype", "cell_state", "final_annotation"):
                    if col in h["obs"] and "categories" in h["obs"][col]:
                        out = sorted({str(c.decode() if isinstance(c, bytes) else c).lower()
                                      for c in h["obs"][col]["categories"][:]})
                        break
        except Exception as _e:
            print(f"  [vocab] {stage}: {type(_e).__name__}, falling back", flush=True)
    _VOCAB[stage] = out
    return out


def rown(M): r=M.sum(1,keepdims=True); r[r==0]=1; return M/r
def xtab(s,t,sl,tl):
    # Source labels and predicted labels are joined by position: entry i of `s` must be the source cell from which entry i of `t`
    # was generated. Unequal lengths mean that the prediction was generated from other cells, so this is an error.
    if len(s) != len(t):
        raise ValueError(
            f"xtab: positional join needs equal lengths, got {len(s)} source labels vs {len(t)} "
            f"predicted labels. The prediction was generated from a different set of cells than the "
            f"labels describe -- re-run inference from the test zarr rather than truncating.")
    si={c:i for i,c in enumerate(sl)}; ti={c:i for i,c in enumerate(tl)}
    M=np.zeros((len(sl),len(tl)))
    for a,b in zip(s,t):
        if a in si and b in ti: M[si[a],ti[b]]+=1
    return M
# held-out target -> (source stage, pair name), from consecutive frames of the zarr
def prev_stage(tgt):
    i=FRAME[tgt]; return nstage(_r0[i-1]) if i>0 else None
PFX="" if SP=="mouse" else f"{SP}_"     # zebrafish evaluation zarrs are named zebrafish_<src>_<tgt>_unknown.zarr
PAIRS=[]
for tgt in HELD:
    src=prev_stage(tgt); zp=f"{TZD}/{PFX}{src}_{tgt}_unknown.zarr"
    if src and os.path.isdir(zp): PAIRS.append((src,tgt,f"{PFX}{src}_{tgt}"))
print(f"{SP}: {len(PAIRS)} test pairs:",[p[2] for p in PAIRS])
# Rows that are always scored: label -> prediction tag (pred_<tag>_<target>_unknown.npy) of the reference methods.
# A label whose prediction file is absent is skipped.
_sfx="_alltime_hoct" if SP=="mouse" else ""
# Chained predictions whose tag has no "_rollout" part. Used only in rollout mode.
ROLLOUT_OK={"copyroll"}
MODELS={# exact source cells of the evaluation zarr, row-aligned (copy floor)
        "copy_source":f"copyexact{'' if SP=='mouse' else '_zebra'}",
        # 2,500 cells drawn with replacement from the source population (row i is not source row i)
        "resample":f"copy_source{_sfx}",
        # cell-level emissions that are not row-aligned
        "1nn_cellret":f"1nn_sc_ct_{SP}",
        "linbulk_scemit":f"perctlin_adj{'_hoct' if SP=='mouse' else '_zebra'}",
        "Linear":f"traj_linear_adj{_sfx if SP=='mouse' else '_alltime'}"}
# CTMAP_EXTRA="label=prediction_tag,label2=tag2" adds the model rows (Devo arms and seeds, STATE, CellFlow, rollout copy floor).
for _kv in filter(None, os.environ.get("CTMAP_EXTRA","").split(",")):
    _lab,_nm=_kv.split("="); MODELS[_lab.strip()]=_nm.strip()
def ot_arrays(src,tgt):
    # Reference = all-timepoint training zarr, a per-cell coupling (source frame row-aligned to its transported target frame).
    # The two frames of an evaluation zarr are independent samples and are not a coupling.
    fs,ft=FRAME[src],FRAME[tgt]; s=np.char.lower(dec(ZCT[:,fs])); t=np.char.lower(dec(ZCT[:,ft]))
    k=(s!="")&(s!="nan")&(t!="")&(t!="nan"); return s[k],t[k]
CTLCACHE = str(P.mkdir(P.CT_LABEL_CACHE))


def pred_fp(name, tgt):
    """Fingerprint of the prediction file of a row: "<size>_<mtime>", or "" if absent. A stored row is reused only when the
    fingerprint is unchanged."""
    f = f"{PREDS}/pred_{name}_{tgt}_unknown.npy"
    if not os.path.exists(f):
        return ""
    st = os.stat(f)
    return f"{st.st_size}_{int(st.st_mtime)}"


def model_tgt_ct(name,tgt,cache):
    f=f"{PREDS}/pred_{name}_{tgt}_unknown.npy"
    if not os.path.exists(f): return None
    # Same key and same (not floored) input as the scorer of Tasks 1 and 2, so the label is a lookup of what that scorer computed.
    pred=np.load(f).astype(np.float32)
    if cache is not None:
        return np.char.lower(np.asarray(
            _CTLC.get_or_compute(f, SP, name, lambda: AC.knn_ct_assign_cached(pred, cache)),
            dtype=str))
    # no PCA cache for this target stage: neighbours in gene space against all real cells of the stage
    st=os.stat(f)
    key=f"{CTLCACHE}/{SP}__{name}__{tgt}__{st.st_size}_{int(st.st_mtime)}.npy"
    if not os.environ.get("CTMAP_FORCE") and os.path.exists(key):
        return np.asarray(np.load(key, allow_pickle=True), dtype=str)
    rX,rct,_=AC.load_real(tgt,SP); out=np.char.lower(np.asarray(AC.knn_ct_assign(pred,rX,rct),dtype=str))
    try:
        np.save(key, out)
    except Exception as _e:
        print(f"  [ct-label-cache] save failed ({type(_e).__name__}), continuing", flush=True)
    return out
# Rows and matrices that are already in the output files are kept; only missing (model, pair) combinations are computed.
# CTMAP_FORCE=1 recomputes everything.
_FORCE = os.environ.get("CTMAP_FORCE")
matrices={}; rows=[]
# CTMAP_OUT_SUFFIX keeps the rollout table separate from the one-step table.
_SFX = os.environ.get("CTMAP_OUT_SUFFIX", "")
_old_csv=f"{OUTDIR}/ct_alignment{_SFX}_{SP}.csv"
_done=set(); _done_fp={}
if os.path.exists(_old_csv) and not _FORCE:
    import csv as _csv
    with open(_old_csv) as _f:
        for _r in _csv.DictReader(_f):
            # a blank cell means "not recorded" and is read as None, not as 0
            def _num(k, v):
                if v is None or v == "":
                    return None
                if k in ("row_r", "top1", "cov_mass", "r_on_cov"):
                    return float(v)
                # through float, so that "49" and "49.0" both parse
                return int(float(v)) if k.startswith("n_") else v
            _rr = {k: _num(k, v) for k, v in _r.items()}
            _rr.setdefault("pred_fp", "")
            rows.append(_rr)
            _done.add((_r["model"], _r["pair"]))
            _done_fp[(_r["model"], _r["pair"])] = (_r.get("pred_fp") or "")
    _npz=f"{OUTDIR}/ct_matrices{_SFX}_{SP}.npz"
    if os.path.exists(_npz):
        _z=np.load(_npz, allow_pickle=True); matrices={k:_z[k] for k in _z.files}
    print(f"cache: {len(_done)} (model,pair) rows kept from {os.path.basename(_old_csv)}")
for src,tgt,pair in PAIRS:
    cache=AC.load_pca_cache(PCACHE,SP,tgt)
    s_raw,t_raw=ot_arrays(src,tgt)                    # real OT coupling (all-timepoint zarr)
    real_tgt=set(np.char.lower(np.asarray(cache["real_ct"],dtype=str))) if cache is not None else set(t_raw)
    # Fixed vocabulary for both axes: the annotation of the stage, united with the types in the OT reference. Every model is
    # scored on the same matrix.
    _vs, _vt = raw_ct_vocab(src), raw_ct_vocab(tgt)
    sl=sorted(set(s_raw) | set(_vs or [])); tl=sorted(set(real_tgt) | set(_vt or []))
    O=xtab(s_raw,t_raw,sl,tl); matrices[f"{pair}|OT"]=O
    matrices[f"{pair}|labels_src"]=np.array(sl,dtype=object); matrices[f"{pair}|labels_tgt"]=np.array(tl,dtype=object)
    tz=zarr.open(f"{TZD}/{pair}_unknown.zarr",mode="r"); src_ct=np.char.lower(dec(tz["real_cell_type"][:,0]))
    # Rollout mode: the source of a chained prediction is the model's own output of the previous step, so the row labels are the
    # cell types assigned to the generated cells at the source stage. The scorer of Tasks 1 and 2 stored them in ct_label_cache.
    GENSRC = os.environ.get("CTMAP_GENSRC") == "1"
    _prev = {p[1]: p[0] for p in [(a_, b_) for a_, b_, _ in PAIRS]}   # target -> its source stage
    def gensrc_ct(name, src_stage):
        """Labels of the generated cells of this model at the source stage, from the shared cache (never computed here)."""
        f = f"{PREDS}/pred_{name}_{src_stage}_unknown.npy"
        if not os.path.exists(f):
            return None
        lab = _CTLC.get(f, SP, name)
        return None if lab is None else np.char.lower(np.asarray(lab, dtype=str))
    # real expression centroids per cell type (stored for the ordering of cell types in the Sankey panels)
    def _cent(stage,cts):
        try:
            rX,rct,_=AC.load_real(stage,SP); rct=np.char.lower(np.asarray(rct,dtype=str))
            return np.array([rX[rct==c].mean(0) if (rct==c).any() else np.zeros(rX.shape[1],dtype=np.float32) for c in cts],dtype=np.float32)
        except Exception: return np.zeros((len(cts),1),dtype=np.float32)
    sX=np.asarray(tz["video"][:,0,:],dtype=np.float32); nsc=min(len(sX),len(src_ct))
    src_cent=np.array([sX[:nsc][src_ct[:nsc]==c].mean(0) if (src_ct[:nsc]==c).any() else np.zeros(sX.shape[1],dtype=np.float32) for c in sl],dtype=np.float32)
    matrices[f"{pair}|src_cent"]=src_cent; matrices[f"{pair}|tgt_cent"]=_cent(tgt,tl)
    for lab,name in MODELS.items():
        # In rollout mode only chained predictions are scored: a tag with "rollout", or a tag listed in ROLLOUT_OK.
        if GENSRC and "rollout" not in name and name not in ROLLOUT_OK:
            if pair==PAIRS[0][2]:
                print(f"  SKIP {lab}: no chained prediction ('{name}' has no rollout tag and is "
                      f"not in ROLLOUT_OK) -- a one-step prediction is not a rollout", flush=True)
            continue
        if (lab,pair) in _done and f"{pair}|{lab}" in matrices:
            # stored row: reused only if the prediction file has the stored fingerprint
            _now = pred_fp(name, tgt)
            if _done_fp.get((lab, pair)) and _done_fp[(lab, pair)] == _now:
                continue
            if _done_fp.get((lab, pair)) and _done_fp[(lab, pair)] != _now:
                print(f"  STALE {lab} @ {pair}: prediction changed since this row was written "
                      f"({_done_fp[(lab,pair)]} -> {_now}) -- recomputing", flush=True)
        tct=model_tgt_ct(name,tgt,cache)
        if tct is None: continue
        _src_ct = src_ct
        # Source labels per model. A method that does not emit on the source cells of the evaluation zarr records the source cell
        # type of each of its rows in srcct_<tag>_<target>_unknown.npy; that file is used when present.
        _own = f"{PREDS}/srcct_{name}_{tgt}_unknown.npy"
        if os.path.exists(_own):
            _src_ct = np.char.lower(np.asarray(np.load(_own, allow_pickle=True), dtype=str))
        if GENSRC:
            _g = gensrc_ct(name, src)
            if _g is None:
                print(f"  SKIP {lab} @ {pair}: no cached generated-source labels "
                      f"(run T1/T2 rollout scoring first)", flush=True)
                continue
            _src_ct = _g
        try:
            M=xtab(_src_ct,tct,sl,tl)
        except ValueError as _e:
            # a model with a different row count is reported and skipped; it does not stop the other models
            print(f"  SKIP {lab} @ {pair}: {_e}", flush=True); continue
        matrices[f"{pair}|{lab}"]=M
        # Alignment with the OT coupling. Per-row Pearson r clipped at 0, weighted by the REAL OT mass of the row; a row that the
        # model did not populate scores 0 at full weight, so coverage is part of the metric.
        Or,Mr=rown(O),rown(M); w=O.sum(1); w=w/max(w.sum(),1e-9); rs=[]
        for i in range(len(sl)):
            if O[i].sum()==0 or Or[i].std()==0:
                continue                                  # no real mass here: nothing to predict
            if M[i].sum()==0 or Mr[i].std()==0:
                rs.append((0.0, w[i], False, False)); continue   # model produced nothing -> 0
            _r=float(np.corrcoef(Mr[i],Or[i])[0,1])
            rs.append((max(_r,0.0), w[i], Mr[i].argmax()==Or[i].argmax(), True))
        _den=max(sum(ww for _,ww,_,_ in rs),1e-9)
        row_r=float(np.sum([r*ww for r,ww,_,_ in rs])/_den) if rs else np.nan
        top1=float(np.sum([ww for _,ww,ok,_ in rs if ok])) if rs else np.nan
        # row_r == cov_mass * r_on_cov. cov_mass: real OT mass of the source types that the model populated; r_on_cov: quality of
        # the transitions of the populated rows.
        _cov=sum(ww for _,ww,_,c in rs if c)
        cov_mass=float(_cov/_den) if rs else np.nan
        r_on_cov=float(np.sum([r*ww for r,ww,_,c in rs if c])/max(_cov,1e-9)) if rs else np.nan
        rows.append(dict(species=SP,pair=pair,model=lab,pred_fp=pred_fp(name,tgt),
                         n_src_CT=len(sl),n_tgt_CT=len(tl),
                         n_src_covered=int((M.sum(1)>0).sum()),n_tgt_covered=int((M.sum(0)>0).sum()),
                         row_r=round(row_r,4),top1=round(top1,4),
                         cov_mass=round(cov_mass,4),r_on_cov=round(r_on_cov,4)))
        print(f"  {pair:16s} {lab:12s} row_r={row_r:.3f} top1={top1:.3f} "
              f"(cov={cov_mass:.2f} x r={r_on_cov:.3f})")
np.savez(f"{OUTDIR}/ct_matrices{_SFX}_{SP}.npz",**matrices)
if not rows:
    # In rollout mode every model is skipped when the generated-source labels are not in ct_label_cache yet.
    print(f"NO ROWS for ct_alignment{_SFX}_{SP} -- every (model,pair) was skipped. In gensrc mode "
          f"that means the generated-source labels are not in ct_label_cache yet: run T1/T2 "
          f"ROLLOUT scoring first, and pass rollout tags (manifest.py --ctmap_extra <task> "
          f"--rollout).", flush=True)
    raise SystemExit(0)
with open(f"{OUTDIR}/ct_alignment{_SFX}_{SP}.csv","w",newline="") as fo:
    # one row per (model, pair); a recomputed row replaces the row that was read from the table (last one wins)
    _seen={}
    for _r in rows:
        _seen[(_r.get("model"), _r.get("pair"))]=_r
    _dedup=list(_seen.values())
    if len(_dedup)!=len(rows):
        print(f"  dedup: {len(rows)} -> {len(_dedup)} rows "
              f"({len(rows)-len(_dedup)} superseded by a recomputed row)")
    rows=_dedup
    _fields=list({k: None for _r in rows for k in _r}.keys())   # union of the columns
    w=csv.DictWriter(fo,fieldnames=_fields,restval=""); w.writeheader(); w.writerows(rows)
print(f"saved ct_matrices{_SFX}_{SP}.npz + ct_alignment{_SFX}_{SP}.csv")
