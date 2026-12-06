#!/usr/bin/env python
"""Glioblastoma organoids: level of the tumour cell-state programmes early and late in culture (step 10 of methods/3_05_glioblastoma_organoids.md; Figure 3D).

Programmes: the meta-modules of Neftel et al. 2019 (configs/neftel2019/, column SYMBOL), restricted to the 1,925 panel genes;
cycling = G1/S and G2/M together, MES-like = MES1 and MES2, NPC-like = NPC1 and NPC2. The level of a programme in a sample is
the mean over its genes of the mean log expression of the sample.
  healthy_early / healthy_late   every (study, day) sample of eight healthy brain organoid studies at days 10 to 21 / 147 to 192
  tumour_wk2                     real week-2 cells of each patient
  tumour_change_real             real week 24 minus week 2
  tumour_change_devo             Devo prediction for day 168 (mean of 3 training seeds) minus the source cells
  tumour_change_linear           linear trend of healthy organoids fitted on all training days (dtlinpop) minus the source cells

Inputs   organoid cache (modules/organoid_cache.py, basis `all`) of the eight healthy studies and of gbm_<patient>
         $DEVO_PAPER_WORK/organoid_disease/gbm/preds/pred_d1_ast_*, pred_copy_*, pred_dtlinpop_* (steps 6 and 7 of methods/3_05_glioblastoma_organoids.md)
Outputs  <out>/gbm_state_levels_per_sample.csv   one row per (programme, group, sample); the table
                                                 source_data/organoid_disease/gbm_state_levels_per_sample.csv
         <out>/gbm_state_levels.csv              the means per programme
         <out>/gbm_states.csv                    change per programme and patient, with r over the genes of the programme
         <out> = $DEVO_PAPER_WORK/organoid_disease/gbm/tables, or the first argument.

    python pipeline/organoid_disease/scoring/gbm_state_levels.py [out_dir]
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
from common.paths import WORK

import disease_common as C
import organoid_common as OC
import organoid_cache as OCache

P = str(WORK / "organoid_disease" / "gbm" / "preds")
O = sys.argv[1] if len(sys.argv) > 1 else str(WORK / "organoid_disease" / "gbm" / "tables"); os.makedirs(O, exist_ok=True)
NF = str(Path(__file__).resolve().parents[1] / "configs" / "neftel2019"); PAT = ["8165C", "8165PV", "8167"]
genes = np.load(C.GENES, allow_pickle=True).astype(str); gi = {g: i for i, g in enumerate(genes)}
rd = lambda s: [g for g in pd.read_csv(f"{NF}/NEFTEL_{s}_2019.tsv", sep="\t")["SYMBOL"].astype(str) if g in gi]
SETS = {"cycling": sorted(set(rd("G1.S")) | set(rd("G2.M"))), "MES-like": sorted(set(rd("MES1")) | set(rd("MES2"))), "AC-like": rd("AC"), "OPC-like": rd("OPC"), "NPC-like": sorted(set(rd("NPC1")) | set(rd("NPC2")))}
SUB = {"MES1": rd("MES1"), "MES2 (hypoxia)": rd("MES2"), "NPC1": rd("NPC1"), "NPC2": rd("NPC2"), "G1/S": rd("G1.S"), "G2/M": rd("G2.M")}
E_, L_ = [], []
for st in ["brain_bha", "brain_fio", "brain_fle", "brain_he", "brain_kan", "brain_pau", "brain_tre", "brain_uzq"]:
    OCache._ensure_registered(st)
    for d in OC.study_days(st):
        if 10 <= d <= 21:
            E_.append(OCache.load(st, d, "all")["pop"].astype(np.float64))
        if 147 <= d <= 192:
            L_.append(OCache.load(st, d, "all")["pop"].astype(np.float64))
E_, L_ = np.array(E_), np.array(L_); T = {}
for p in PAT:
    pat = f"gbm_{p}"; b = f"{pat}_d14_d168"; src = np.load(f"{P}/pred_copy_{b}_unknown.npy").astype(np.float64).mean(0)
    w2, w24 = OCache.load(pat, 14, "all")["pop"].astype(np.float64), OCache.load(pat, 168, "all")["pop"].astype(np.float64)
    T[p] = dict(wk2=w2, real=w24 - w2, devo=np.mean([np.load(f).astype(np.float64).mean(0) - src for f in sorted(glob.glob(f"{P}/pred_d1_ast_{pat}_s*_1s_{b}_unknown.npy"))], 0),
                linear=np.load(f"{P}/pred_dtlinpop_{b}_unknown.npy").astype(np.float64).mean(0) - src)
rows = []
for grp, S in (("state", SETS), ("module", SUB)):
    for k, g in S.items():
        ix = [gi[x] for x in g]; rec = dict(kind=grp, state=k, n=len(ix), healthy=float((L_.mean(0) - E_.mean(0))[ix].mean()))
        for p in PAT:
            for m in ("real", "devo", "linear"):
                rec[f"{m}_{p}"] = float(T[p][m][ix].mean())
            rec[f"r_devo_{p}"] = float(np.corrcoef(T[p]["devo"][ix], T[p]["real"][ix])[0, 1]); rec[f"r_linear_{p}"] = float(np.corrcoef(T[p]["linear"][ix], T[p]["real"][ix])[0, 1])
        rows.append(rec)
pd.DataFrame(rows).to_csv(f"{O}/gbm_states.csv", index=False)

# Level of every programme at the start and at the end. First three: programmes whose change Devo predicts; then the others.
LV = {"cycling": SETS["cycling"], "MES1": SUB["MES1"], "AC-like": SETS["AC-like"], "MES2 (hypoxia)": SUB["MES2 (hypoxia)"], "OPC-like": SETS["OPC-like"], "NPC-like": SETS["NPC-like"]}
lv, per = [], []
for k, g in LV.items():
    ix = [gi[x] for x in g]; s0 = np.mean([T[p]["wk2"][ix].mean() for p in PAT]); end = {m: s0 + np.mean([T[p][m][ix].mean() for p in PAT]) for m in ("real", "devo", "linear")}
    he, hl = E_[:, ix].mean(1), L_[:, ix].mean(1)
    lv.append(dict(programme=k, genes=len(ix), healthy_early=E_[:, ix].mean(), healthy_late=L_[:, ix].mean(), tumour_wk2=s0, tumour_wk24_real=end["real"], devo=end["devo"], linear=end["linear"]))
    per += [dict(programme=k, genes=len(ix), group="healthy_early", sample=f"healthy_early_{i}", value=v) for i, v in enumerate(he)]
    per += [dict(programme=k, genes=len(ix), group="healthy_late", sample=f"healthy_late_{i}", value=v) for i, v in enumerate(hl)]
    for p in PAT:
        per.append(dict(programme=k, genes=len(ix), group="tumour_wk2", sample=p, value=T[p]["wk2"][ix].mean()))
        per += [dict(programme=k, genes=len(ix), group=f"tumour_change_{m}", sample=p, value=T[p][m][ix].mean()) for m in ("real", "devo", "linear")]
LVT = pd.DataFrame(lv); LVT.to_csv(f"{O}/gbm_state_levels.csv", index=False); print(LVT.round(2).to_string(index=False))
pd.DataFrame(per).to_csv(f"{O}/gbm_state_levels_per_sample.csv", index=False, float_format="%.17g")
print(f"healthy organoids: {len(E_)} samples at day 10-21, {len(L_)} at day 147-192")
print("GBM_STATES_DONE", O)
