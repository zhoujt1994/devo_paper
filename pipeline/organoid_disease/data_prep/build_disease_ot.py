#!/usr/bin/env python
"""Healthy-to-disease training pairs of the human disease atlas by optimal transport (step 1 of methods/3_08_asd_token_effect.md). `solve_pair` is also imported by build_schwarz.py.

For every trained disease and every publication with a healthy control of the same study, the healthy and the disease cells
(training split, at most 20,000 per side) are embedded by a PCA of the merged matrix (no batch correction between healthy and
disease: the disease effect is the signal) and coupled with moscot TemporalProblem (epsilon 0.005, tau_a 0.95, tau_b 0.99995;
low rank 2,000 when both sides exceed 2,500 cells). A pair is a uniformly drawn healthy cell and one draw from its coupling
row. A group whose pairs carry less than 0.9 of the real change in cell-type composition is solved again with a balanced
source marginal (tau_a 1.0); the build fails when a group stays below --min_slope although its real change is measurable
(L1 above 0.15). With --lane_split the coupling of the named disease is solved inside each `sample` (for Li 2023 a
sequencing lane). With --holdout_donors one disease donor and one control donor per eligible disease are withheld.
growth_factor is the cell type for half of the pairs and `unknown` for the other half. Every solve is cached.

The launcher run_ot_build_v3C.sh gives the arguments of the build that the paper uses.
Inputs   disease atlas on the model scale (disease_common.load_atlas) and its cell split; stage tables in SP.BASE
Outputs  --out (zarr: video [n, 2, 1925], stage, species, drug, disease, growth_factor, real_cell_type, neigh_graph),
         <out>.holdout_donors.json, --cache_dir/<disease>__<publication>.npz, SP.DIS/<name>_build_stats.csv
Environment: moscot and JAX (GPU for the solves).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import os
import sys
import argparse
import numpy as np
import pandas as pd

import disease_common as C

MAX_CELLS_OT = 20000          # per side, matches devo's OT convention
N_PAIRS_TOTAL = 440_000       # same size as the build it replaces
P_UNKNOWN = 0.5               # half-known / half-unknown growth_factor


def _stage_grid():
    """Organoid culture days present in BOTH training tables (u and stage text embedding)."""
    ev = str(SP.BASE)
    days = []
    for f in (os.environ.get("DEVO_STAGE_U_PATH") or f"{ev}/stage_U_label_v2_alltime.tsv",
              os.environ.get("DEVO_STAGE_EMBED_PATH") or f"{ev}/GPT_embeddings_stage_alltime.tsv"):
        idx = pd.read_csv(f, sep="\t", index_col=0, usecols=[0]).index.astype(str)
        days.append({int(x.rsplit(" ", 1)[1]) for x in idx
                     if x.startswith("human_organoid culture day ")})
    grid = sorted(days[0] & days[1])
    assert grid, "no organoid culture day in both training tables"
    return grid


def solve_pair(Xh, Xd, seed=42, n_pcs=50, tau_a=0.95):
    """Joint PCA on merged healthy+disease, then moscot TemporalProblem (day 0 -> day 1).
    Returns a row-normalised coupling [n_h, n_d]."""
    import anndata
    import scanpy as sc
    from moscot.problems.time import TemporalProblem

    n_h, n_d = len(Xh), len(Xd)
    A = anndata.AnnData(np.vstack([Xh, Xd]).astype(np.float32))
    A.obs["day"] = np.r_[np.zeros(n_h), np.ones(n_d)]
    A.obs["day"] = A.obs["day"].astype("category")
    Z = A.X.copy()
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    A.obsm["X_pcaS"] = sc.pp.pca(Z, n_comps=n_pcs, svd_solver="arpack")

    tp = TemporalProblem(A)
    tp = tp.prepare(time_key="day", joint_attr="X_pcaS", policy="sequential")
    kw = dict(epsilon=0.005, tau_a=tau_a, tau_b=0.99995)
    if min(n_h, n_d) > 2500:
        kw.update(rank=2000, batch_size=3000)
    tp = tp.solve(**kw)
    tm = np.asarray(tp.solutions[(0.0, 1.0)].transport_matrix, dtype=np.float64)
    tm = tm / np.maximum(tm.sum(axis=1, keepdims=True), 1e-12)
    return tm, ("rank-2k" if "rank" in kw else "full-rank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",
                    default=str(SP.DIS / "disease_ot_trainset.zarr"))
    ap.add_argument("--cache_dir",
                    default=str(SP.DIS / "disease_ot_cache"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_pairs", type=int, default=N_PAIRS_TOTAL)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--holdout_donors", action="store_true",
                    help="withhold one disease donor and one control donor per eligible disease "
                         "from the OT entirely, so the evaluation can test a NEW donor")
    ap.add_argument("--stage_mode", default="placeholder", choices=["placeholder", "realday"],
                    help="placeholder: the atlas's own 'organoid culture long' (u=0.826 for every "
                         "cell). realday: 'organoid culture day <age>', giving each pair its true "
                         "absolute u. realday is ONLY safe under a full freeze "
                         "(DEVO_TRAIN_ONLY=disease_embed): each disease sits at one age, so a "
                         "trainable backbone could read the disease off the day token. Delta-u is "
                         "0 either way -- the contrast is at matched age.")
    ap.add_argument("--diseases", default=None,
                    help="comma list of diseases to TRAIN (default: disease_common.TRAINED). The build of the paper "
                         "adds 'Autism spectrum disorder' (Li 2023: Control2 -> 36 knockouts).")
    ap.add_argument("--exclude", default="",
                    help="comma list removed from the trained set (run B: Schizophrenia)")
    ap.add_argument("--age_override", default="",
                    help="'Pub, Year=DAY;...' for publications whose atlas age is missing or is not a "
                         "culture day. Wang, 2020=52 is published ('collected at div 52'; its P12/P13 "
                         "are iPSC passages). Applied under --stage_mode realday only.")
    ap.add_argument("--lane_split", default="",
                    help="comma list of diseases whose coupling is solved WITHIN each `sample` of the "
                         "publication. For Li 2023 a sample is a sequencing lane, and the control's "
                         "neuron fraction ranges 0.30-0.80 across lanes, more "
                         "than the knockout effect, so a pooled coupling pairs across lanes.")
    ap.add_argument("--min_slope", type=float, default=0.85,
                    help="every group's pairs must carry the real composition change: slope of "
                         "(target - source) on (disease - control) cell-type proportions. A group below 0.9 is re-solved with a balanced source "
                         "marginal (tau_a=1.0); below --min_slope after that, the build fails.")
    ap.add_argument("--chunk_rows", type=int, default=1,
                    help="rows per zarr chunk. 1 is the legacy layout (1 I/O per sample, ~10x slower "
                         "training). The build of the paper uses 64.")
    args = ap.parse_args()
    DISEASES = ([x.strip() for x in args.diseases.split(",") if x.strip()]
                if args.diseases else list(C.TRAINED))
    DISEASES = [d for d in DISEASES if d not in {x.strip() for x in args.exclude.split(",") if x.strip()}]
    assert DISEASES and all(d in C.CONTROL_PUB and C.CONTROL_PUB[d] for d in DISEASES), DISEASES
    print(f"TRAINED DISEASES ({len(DISEASES)}): {DISEASES}", flush=True)
    # The coupling cache is keyed only by (disease, publication). A build whose cell SET differs
    # (donor hold-out) must never read another build's cache: the cached src/tgt/hs/ds would
    # silently re-insert the held-out donors. Refuse the legacy cache for any non-legacy build.
    _legacy_cache = os.path.abspath(str(SP.DIS / "disease_ot_cache"))
    if os.path.abspath(args.cache_dir) == _legacy_cache and (args.holdout_donors or args.diseases
                                                             or args.exclude):
        sys.exit("non-legacy build must use its own --cache_dir (the legacy cache holds couplings "
                 "solved on a different cell set)")
    rng = np.random.default_rng(args.seed)

    a = C.load_atlas()
    masks = C.atlas_split_masks(np.asarray(a.obs_names, dtype=str))
    train = masks["train"]
    obs = a.obs

    # ---------------------------------------------------------------- DONOR HOLD-OUT
    # The shipped split is BY CELL: all 89 samples appear in BOTH train and test (0 test-only
    # donors), so "held-out cells" came from donors the model trained on. Every disease number
    # measured under it is therefore "new cells, seen donor".
    #
    # --holdout_donors withholds one DONOR per eligible disease from the coupling entirely, so the
    # held-out donor's cells appear on NEITHER side of the OT -- the requirement that makes the
    # later evaluation a genuine new-donor test. There is no donor-to-donor correspondence to
    # solve (disease and control are different individuals), so the OT is still between the SET of
    # train-donor disease cells and the SET of train-donor control cells within a publication;
    # only the membership of those sets changes.
    #
    # Eligible = >=2 disease donors AND >=2 control donors:
    #   Schizophrenia 3/4, ALS 4/4, Fragile-X 3/3, Microcephaly 2/3, Pitt-Hopkins 4/4.
    #   Alzheimer's (1 disease donor) and Neuronal heterotopia (1 control donor) are NOT eligible:
    #   they still contribute training pairs, they simply cannot be evaluated donor-held-out.
    held_donors = {}
    if args.holdout_donors:
        samp = obs["sample"].astype(str).values
        for d in DISEASES:
            if d == "Autism spectrum disorder":
                # Li 2023 has no donors: `sample` is a 10x lane holding up to 37 conditions
                # Withholding a lane is not a donor test.
                print(f"  [donor] {d}: NOT eligible (Li 2023 `sample` is a lane, not a donor)",
                      flush=True)
                continue
            pub = C.CONTROL_PUB.get(d)
            dmask = (obs["disease_display"] == d).values
            cmask = (obs["disease_display"] == "healthy").values
            if pub is not None:
                dmask &= (obs["pub"] == pub).values
                cmask &= (obs["pub"] == pub).values
            _dsamp = sorted(set(samp[dmask])); _csamp = sorted(set(samp[cmask]))
            if len(_dsamp) < 2 or len(_csamp) < 2:
                print(f"  [donor] {d}: NOT eligible (disease donors {len(_dsamp)}, "
                      f"control {len(_csamp)})", flush=True)
                continue
            hd, hc = rng.choice(_dsamp), rng.choice(_csamp)
            held_donors[d] = {"disease_donor": str(hd), "control_donor": str(hc)}
            drop = (samp == hd) | (samp == hc)
            train = train & ~drop
            print(f"  [donor] {d}: holding out disease donor {hd!r} and control donor {hc!r} "
                  f"({int(drop.sum()):,} cells removed from the coupling)", flush=True)
        import json as _json
        with open(f"{args.out}.holdout_donors.json", "w") as fh:
            _json.dump(held_donors, fh, indent=2)
        print(f"  [donor] wrote {args.out}.holdout_donors.json ({len(held_donors)} diseases)",
              flush=True)

    LANE_SPLIT = {x.strip() for x in args.lane_split.split(",") if x.strip()}
    _VOC = sorted(obs["annot_level_2_plus"].dropna().astype(str).unique())

    def _slope(cth_, ctd_, src_, tgt_):
        """How much of the real composition change the pairs carry (1.0 = all of it)."""
        pr = lambda x: C.proportions(np.asarray(x, dtype=str), _VOC).reindex(_VOC).fillna(0).values
        real = pr(ctd_) - pr(cth_); pair = pr(ctd_[tgt_]) - pr(cth_[src_])
        return float(np.dot(pair, real) / max(np.dot(real, real), 1e-12)), float(np.abs(real).sum())

    groups = []
    for d in DISEASES:
        pubs = sorted(obs.loc[(obs["disease_display"] == d).values & train, "pub"].unique())
        for pub in pubs:
            hi = np.where((obs["pub"] == pub).values & (obs["disease_display"] == "healthy").values & train)[0]
            di = np.where((obs["pub"] == pub).values & (obs["disease_display"] == d).values & train)[0]
            if d in LANE_SPLIT:
                _s = obs["sample"].astype(str).values
                for lane in sorted(set(_s[hi]) | set(_s[di])):
                    h2, d2 = hi[_s[hi] == lane], di[_s[di] == lane]
                    if len(h2) >= 50 and len(d2) >= 50:
                        groups.append((d, f"{pub}#{lane}", h2, d2))
                    else:
                        print(f"  skip {d} / {pub} lane {lane}: healthy={len(h2)} disease={len(d2)}",
                              flush=True)
                continue
            if len(hi) >= 50 and len(di) >= 50:
                groups.append((d, pub, hi, di))
            else:
                print(f"  skip {d} / {pub}: healthy={len(hi)} disease={len(di)}", flush=True)

    print(f"\n{len(groups)} (disease, publication) groups with a within-study control:", flush=True)
    for d, pub, hi, di in groups:
        print(f"  {d:38s} {pub:16s} healthy={len(hi):6d} disease={len(di):6d}", flush=True)

    # equal budget per DISEASE; split within a disease across its publications by disease-cell count
    per_dis = args.n_pairs // len(DISEASES)
    alloc = {}
    for d in DISEASES:
        gs = [g for g in groups if g[0] == d]
        tot = sum(len(g[3]) for g in gs) or 1
        for g in gs:
            alloc[(g[0], g[1])] = int(round(per_dis * len(g[3]) / tot))
    print(f"\npair budget per disease = {per_dis}", flush=True)

    vids, stages, specs, drugs, diss, gfs, rcts, ngs = [], [], [], [], [], [], [], []
    stats = []
    for d, pub, hi, di in groups:
        n_want = alloc[(d, pub)]
        if n_want <= 0:
            continue
        hs = rng.choice(hi, size=min(MAX_CELLS_OT, len(hi)), replace=False)
        ds = rng.choice(di, size=min(MAX_CELLS_OT, len(di)), replace=False)
        Xh = np.asarray(a.X[hs], dtype=np.float32)
        Xd = np.asarray(a.X[ds], dtype=np.float32)
        cth = obs["annot_level_2_plus"].values[hs].astype(str)
        ctd = obs["annot_level_2_plus"].values[ds].astype(str)
        print(f"\n=== {d} / {pub}: solving {len(hs)} -> {len(ds)} for {n_want} pairs ===", flush=True)
        if args.dry_run:
            continue
        os.makedirs(args.cache_dir, exist_ok=True)
        ck = os.path.join(args.cache_dir,
                          f"{d}__{pub}".replace(" ", "_").replace(",", "").replace("/", "_") + ".npz")
        if os.path.exists(ck):
            z = np.load(ck, allow_pickle=True)
            src, tgt, unk, mode = z["src"], z["tgt"], z["unk"], str(z["mode"])
            # CRITICAL: src/tgt index into the SUBSAMPLE that was drawn when the cache was
            # written. hs/ds above were re-drawn from a different RNG state on this run, so the
            # cached indices would silently point at the wrong cells. Restore the saved subsample.
            hs, ds = z["hs"], z["ds"]
            Xh = np.asarray(a.X[hs], dtype=np.float32)
            Xd = np.asarray(a.X[ds], dtype=np.float32)
            cth = obs["annot_level_2_plus"].values[hs].astype(str)
            ctd = obs["annot_level_2_plus"].values[ds].astype(str)
            print(f"    CACHED ({mode}) -- solve skipped, subsample restored "
                  f"({len(hs)} -> {len(ds)})", flush=True)
        else:
            def _draw(tm_):
                src_ = rng.integers(0, len(hs), size=n_want)
                cum = np.cumsum(tm_, axis=1)
                u = rng.random(n_want)
                tgt_ = np.array([int(np.searchsorted(cum[s], x * cum[s][-1])) for s, x in zip(src_, u)])
                return src_, np.clip(tgt_, 0, len(ds) - 1)
            tm, mode = solve_pair(Xh, Xd, seed=args.seed)
            src, tgt = _draw(tm)
            _sl, _mag = _slope(cth, ctd, src, tgt)
            print(f"    solved ({mode}); pairs carry {_sl:.2f} of the real composition change", flush=True)
            if _sl < 0.9 and _mag > 0.02:
                # Unbalanced source marginal (tau_a=0.95) lets control cells carry unequal mass;
                # drawing sources uniformly then discards that mass, and with a large size
                # imbalance the composition change is lost. Balanced source marginal fixes it.
                tm, mode = solve_pair(Xh, Xd, seed=args.seed, tau_a=1.0)
                mode = mode + ", tau_a=1.0"
                src, tgt = _draw(tm)
                _sl, _mag = _slope(cth, ctd, src, tgt)
                print(f"    RE-SOLVED balanced ({mode}); pairs now carry {_sl:.2f}", flush=True)
            unk = rng.random(n_want) < P_UNKNOWN
            np.savez_compressed(ck, src=src, tgt=tgt, unk=unk, mode=mode,
                                hs=hs, ds=ds)
            print(f"    cached -> {ck}", flush=True)
        gf_pair = np.stack([np.where(unk, "unknown", cth[src]),
                            np.where(unk, "unknown", ctd[tgt])], axis=1)

        vids.append(np.stack([Xh[src], Xd[tgt]], axis=1))
        n = n_want
        # STAGE. `placeholder` writes the atlas's own C.LONG_STAGE ('organoid culture long',
        # u=0.826 for every cell regardless of true age) -- which is why the shipped disease
        # trainset has Delta-u = 0 AND the wrong absolute u. `realday` writes the true age, so a
        # pair sits where it belongs on the u axis. Delta-u is 0 under BOTH, because the coupling
        # is healthy->disease at matched age; realday fixes position, not time signal.
        if args.stage_mode == "realday":
            _ages = obs["age"].astype(str).values.copy()
            for _kv in [x for x in args.age_override.split(";") if x.strip()]:
                _p, _d = _kv.rsplit("=", 1)
                _m = (obs["pub"] == _p.strip()).values
                assert _m.any(), f"--age_override: no cells for publication {_p.strip()!r}"
                _ages[_m] = str(int(_d))
                print(f"    [age_override] {_p.strip()}: {int(_m.sum()):,} cells -> day {int(_d)}",
                      flush=True)
            # SNAP to the day grid that the TRAINING tables carry (u table AND stage text
            # embedding). Days 33 (Jabali) and 85 (Vanova) exist in neither,
            # and an unknown label would KeyError in dataset.py. Nearest grid day, ties -> later.
            _grid = _stage_grid()
            def _snap(day):
                return min(_grid, key=lambda g: (abs(g - day), -g))
            def _stg(ix):
                out = np.empty(len(ix), dtype=object)
                for k, i in enumerate(ix):
                    try:
                        out[k] = f"organoid culture day {_snap(int(float(_ages[i])))}"
                    except (TypeError, ValueError):
                        out[k] = C.LONG_STAGE          # 'nan'/'P12' ages have no numeric day
                return out
            _sp = np.stack([_stg(hs[src]), _stg(ds[tgt])], axis=1)
            stages.append(_sp.astype(str))
        else:
            stages.append(np.full((n, 2), C.LONG_STAGE))
        specs.append(np.full((n, 2), C.SPECIES))
        drugs.append(np.full((n, 2), "none"))
        diss.append(np.stack([np.full(n, "healthy"), np.full(n, d)], axis=1))
        gfs.append(gf_pair)
        rcts.append(np.stack([cth[src], ctd[tgt]], axis=1))
        ngs.append(np.full((n, 2), "none"))

        ct_change = float((cth[src] != ctd[tgt]).mean())
        impl = C.proportions(ctd[tgt], sorted(set(ctd)))
        real = C.proportions(ctd, sorted(set(ctd)))
        r = float(np.corrcoef(impl.values, real.values)[0, 1]) if impl.std() > 0 else np.nan
        _sl, _mag = _slope(cth, ctd, src, tgt)
        stats.append({"disease": d, "pub": pub, "n_pairs": n, "solver": mode,
                      "slope_pair_vs_real_change": _sl, "real_change_l1": _mag,
                      "frac_ct_changing_pairs": ct_change,
                      "r_coupled_vs_real_disease_composition": r,
                      "frac_unknown_gf": float(unk.mean())})
        print(f"    CT-CHANGING pairs = {ct_change:.3f}   (the old build was 0.000 by construction)",
              flush=True)
        print(f"    coupled target composition vs real disease composition: r = {r:.3f}", flush=True)

    st = pd.DataFrame(stats)
    _tag = os.path.basename(args.out.rstrip("/")).replace(".zarr", "")
    st.to_csv(SP.DIS / f"{_tag}_build_stats.csv", index=False)
    print("\n=== BUILD VERIFICATION ===", flush=True)
    print(st.to_string(index=False), flush=True)
    if not args.dry_run:
        # The slope is only measurable where the real change is: with ~5,000 pairs over 17 cell types
        # the sampling noise of a composition difference is ~0.05 in L1, so the gate applies above 0.15.
        _small = st[(st.slope_pair_vs_real_change < args.min_slope) & (st.real_change_l1 <= 0.15)]
        if len(_small):
            print("  [composition] exempt (real change too small to measure a slope):\n"
                  + _small[["disease", "pub", "slope_pair_vs_real_change", "real_change_l1"]].to_string(index=False),
                  flush=True)
        _bad = st[(st.slope_pair_vs_real_change < args.min_slope) & (st.real_change_l1 > 0.15)]
        if len(_bad):
            sys.exit("COMPOSITION CHECK FAILED -- pairs do not carry the real change:\n"
                     + _bad[["disease", "pub", "slope_pair_vs_real_change"]].to_string(index=False))
    if args.dry_run:
        return

    video = np.concatenate(vids, axis=0).astype(np.float32)
    order = rng.permutation(len(video))
    cat = lambda L: np.concatenate(L, axis=0)[order]
    print(f"\ntotal pairs: {video.shape}", flush=True)

    import zarr
    from zarr.storage import LocalStore
    store = LocalStore(args.out)
    root = zarr.group(store=store, overwrite=True)
    comp = zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)
    CR = max(1, int(args.chunk_rows))
    root.create_array("video", data=video[order], chunks=(CR, 2, video.shape[2]), compressor=comp)
    for name, arr in (("stage", cat(stages)), ("species", cat(specs)), ("drug", cat(drugs)),
                      ("disease", cat(diss)), ("growth_factor", cat(gfs)),
                      ("real_cell_type", cat(rcts)), ("neigh_graph", cat(ngs))):
        # ascii-safe: dataset.py casts label chunks with np.asarray(..., dtype=str)
        enc = np.char.encode(np.asarray(arr, dtype=str), "ascii", "replace")
        root.create_array(name, data=enc, chunks=(CR, 2))
    zarr.consolidate_metadata(store)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
