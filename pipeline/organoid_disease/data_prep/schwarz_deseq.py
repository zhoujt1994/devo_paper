#!/usr/bin/env python
"""Mouse cortex: effect of each genotype against wild type by DESeq2 on animal pseudobulks, one stage per run (step 6 of methods/3_08_asd_token_effect.md).

Pseudobulk = raw counts per animal x cell class and per animal over all cells (pseudobulk_all.R), animals with at least 20
cells. Design ~sex + arm when both arms hold both sexes, otherwise ~arm; contrast mutant over wild type; all genes that pass
deseq_util.keep_genes are tested.
  PART 1  per genotype and class (and all cells): the full result table is saved; genes at padj < 0.05 are counted, for all
          genes and for the mouse orthologs of the 1,925-gene panel. Null (class ALL and the largest class): labels
          swapped so that each pseudo-arm is half mutant and half wild type.
  PART 2  (class ALL and the largest class) selection on half A of the animals by DESeq2 (top 200 by p-value), effect on
          half B as the plain difference of mean log2 CPM; r over selected genes against r over all tested genes.
The figure tables use only the result tables of class ALL (`<stage>__<genotype>__ALL.csv`).

usage: schwarz_deseq.py cx_e14 [genotype prefix, e.g. Ash1l]   (one job per stage and genotype: launcher run_schwarz_deseq.sh)
Inputs   SP.H/pseudobulk/<tag>_<level>_{counts,groups}.csv; configs/panel_human_mouse.tsv
Outputs  SP.H/deseq_results/<tag>__<genotype>__<class>.csv ("/" removed from the genotype, spaces of the class as "_"),
         SP.H/deseq_parts/counts_<tag>_<prefix>.csv, split_<tag>_<prefix>.csv
Resources used per job: 8 CPUs, 1.3 GB, 3 minutes. Needs pydeseq2 (0.5.4 was used).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules"))
import schwarz_paths as SP
import itertools
import os
import numpy as np
import pandas as pd

import deseq_util as D

H = str(SP.H)
MIN_CELLS, N_TOP, N_SPLIT = 20, 200, 6


def main(tag, only=None):
    rng = np.random.default_rng(0)
    panel = set(pd.read_csv(SP.PANEL_MAP, sep="\t", header=None)[1].dropna().astype(str))
    os.makedirs(f"{H}/deseq_results", exist_ok=True); os.makedirs(f"{H}/deseq_parts", exist_ok=True)
    rows, splits = [], []
    for lev in ("ALL", "final_annotation_class"):
        cnt_all = pd.read_csv(f"{H}/pseudobulk/{tag}_{lev}_counts.csv", index_col=0).T      # groups x genes
        info = pd.read_csv(f"{H}/pseudobulk/{tag}_{lev}_groups.csv").set_index("group").loc[cnt_all.index]
        big = info.groupby("cls").n_cells.sum().idxmax()
        for cls in sorted(info.cls.unique()):
            ic = info[(info.cls == cls) & (info.n_cells >= MIN_CELLS)]
            wt = list(ic.index[ic.genotype == "WT"])
            for g in sorted(set(ic.genotype) - {"WT"}):
                if only and not g.startswith(only):
                    continue
                mu = list(ic.index[ic.genotype == g])
                if len(mu) < 2 or len(wt) < 2:
                    continue
                meta = pd.DataFrame({"arm": ["D"] * len(mu) + ["K"] * len(wt), "sex": ic.loc[mu + wt, "sex"].astype(str).values}, index=mu + wt)
                both = meta.groupby("arm").sex.nunique().min() >= 2
                design = "~sex + arm" if both else "~arm"
                cnt = cnt_all.loc[mu + wt]
                try:
                    res = D.run(cnt, meta, design, ("arm", "D", "K"))
                except Exception as e:                               # noqa: BLE001
                    print(f"  [{tag}|{g}|{cls}] failed: {str(e)[:80]}", flush=True); continue
                res["in_panel"] = res.index.isin(panel)
                res.to_csv(f"{H}/deseq_results/{tag}__{g.replace('/', '')}__{cls.replace(' ', '_')}.csv")
                sig = res.padj < 0.05
                rec = dict(stage=tag, genotype=g, cls=cls, n_mut=len(mu), n_wt=len(wt), design=design, genes_tested=len(res),
                           deg=int(sig.sum()), panel_tested=int(res.in_panel.sum()), deg_panel=int((sig & res.in_panel).sum()),
                           median_abs_lfc_deg=float(res.log2FoldChange[sig].abs().median()) if sig.any() else np.nan,
                           deg_label_swap=np.nan)
                if cls in ("ALL", big) and len(mu) >= 4 and len(wt) >= 4:
                    hd = list(rng.choice(mu, len(mu) // 2, replace=False)); hk = list(rng.choice(wt, len(wt) - len(wt) // 2, replace=False))
                    m2 = meta.copy(); m2["arm"] = "K"; m2.loc[hd + hk, "arm"] = "D"
                    try:
                        rec["deg_label_swap"] = int((D.run(cnt, m2, "~arm", ("arm", "D", "K")).padj < 0.05).sum())
                    except Exception:                                # noqa: BLE001
                        pass
                    lc = D.logcpm(cnt)
                    combos = [(x, y) for x in itertools.combinations(mu, len(mu) // 2) for y in itertools.combinations(wt, len(wt) // 2)]
                    for j in rng.choice(len(combos), min(N_SPLIT, len(combos)), replace=False):
                        dA, kA = list(combos[j][0]), list(combos[j][1])
                        dB, kB = [x for x in mu if x not in dA], [x for x in wt if x not in kA]
                        try:
                            rA = D.run(cnt.loc[dA + kA], meta.loc[dA + kA], "~arm", ("arm", "D", "K"))
                        except Exception:                            # noqa: BLE001
                            continue
                        rA = rA.dropna(subset=["pvalue", "log2FoldChange"])
                        dB_ = lc.loc[dB, rA.index].mean(0) - lc.loc[kB, rA.index].mean(0)
                        top = rA.sort_values("pvalue").index[:N_TOP]
                        pan = rA.index[rA.index.isin(panel)]; topp = rA.loc[pan].sort_values("pvalue").index[:N_TOP]
                        r = lambda idx: float(np.corrcoef(rA.log2FoldChange[idx], dB_[idx])[0, 1])
                        splits.append(dict(stage=tag, genotype=g, cls=cls, r_all=r(rA.index), r_top=r(top), r_panel_all=r(pan),
                                           r_panel_top=r(topp), sign_top=float((np.sign(rA.log2FoldChange[top]) == np.sign(dB_[top])).mean()),
                                           deg_A=int((rA.padj < 0.05).sum())))
                rows.append(rec)
                print(f"  [{tag}|{g}|{cls}] {len(mu)}/{len(wt)} {design}: DEG {rec['deg']} of {len(res)} (panel {rec['deg_panel']}); swap {rec['deg_label_swap']}", flush=True)
    suf = f"_{only}" if only else ""
    pd.DataFrame(rows).to_csv(f"{H}/deseq_parts/counts_{tag}{suf}.csv", index=False)
    pd.DataFrame(splits).to_csv(f"{H}/deseq_parts/split_{tag}{suf}.csv", index=False)
    assert len(rows) > 0, "no result rows"
    print(f"SCHWARZ_DESEQ_DONE {tag} rows={len(rows)} splits={len(splits)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
