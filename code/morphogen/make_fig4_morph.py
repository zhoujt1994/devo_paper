#!/usr/bin/env python
"""Figure 4B, 4C and Figure S10B to S10F: morphogen screen, response of held-out cocktails.

    python code/morphogen/make_fig4_morph.py            # all panels
    python code/morphogen/make_fig4_morph.py 4B S10D    # only these

No metric is computed here. The response R2 of each well (column `resp_r2`) and the marker-program scores are read
from the tables of the scoring scripts. This script only takes the mean over training seeds per well, the mean,
s.e.m. and median over wells, and paired two-sided Wilcoxon signed-rank tests on the per-well differences. Wherever
a summary table of the scoring scripts holds the same quantity, the value computed here is asserted equal to it.

Devo: gene-space model trained on the morphogen screen with random pairing, seeds 42, 7 and 13.

panel    function    output (panels/)                                 input (source_data/morphogen/)
4B       panel_4b    Figure4/fig4b_response_r2.pdf                    ot_pairing/morph/results/scores_deployed.csv, medians.csv;
                                                                      morph_dose/deployed_copy/results/scores_deployed_copy.csv,
                                                                      medians.csv, paired.csv
4C,S10E  panel_4c    Figure4/fig4c_marker_programs.pdf                m3_rescore/m3_per_well_scores.csv, m3_program_correlations.csv;
                     (axes 1, 2 = Figure 4C; axes 3 = Figure S10E)    morphogen/m3_program_correlations.csv
S10B     panel_s10b  FigureS10/figS10b_induction_background.pdf       morph_bg/results/scores_all.csv, paired.csv
S10C     panel_s10c  FigureS10/figS10c_leave_factor_set_out.pdf       morph_cv/results/scores_all.csv, paired.csv
S10D     panel_s10d  FigureS10/figS10d_realdata_factor_programs.pdf   morphogen/m3_realdata_factor_association.csv,
                                                                      m3_realdata_all_wells.csv
S10F     panel_s10f  FigureS10/figS10f_unseen_dose.pdf                morph_dose/results/scores_{ra100,shh150,shh500}.csv,
                                                                      medians.csv, paired.csv

Each panel also writes a table of the plotted and tested numbers, stats_<panel>.csv, next to its PDF.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import style  # noqa: F401  (sets the matplotlib defaults)
from common.paths import SRC, out

import numpy as np, pandas as pd
import matplotlib as mpl
mpl.rcParams["font.sans-serif"] = "Helvetica"
mpl.rcParams["font.size"] = 8
mpl.rcParams["axes.titlesize"] = 8
mpl.rcParams["axes.labelsize"] = 8
mpl.rcParams["xtick.labelsize"] = 8
mpl.rcParams["ytick.labelsize"] = 7
import matplotlib.pyplot as plt
from matplotlib import cbook
from scipy.stats import wilcoxon

B = str(SRC / "morphogen") + "/"
YLO = -1.0                     # wells with a response R2 below YLO are counted in the stats table (n_below_axis)
# Devo and STATE as in Figure 2. Additive = sum of the single-factor responses, rescaled by k. 1-NN dose = measured
# response of the same factor set at the nearest training dose. Copy background = measured response of the same
# cocktail in the other induction background.
COL = {"Devo": "#2865FF", "STATE": "#c44e52", "Additive": "#CDD4C9", "1-NN dose": "#9FA89A", "Copy background": "#C5CED6"}
KEY = ["cocktail", "plate"]


def close(a, b, tol=1e-9):
    assert np.isfinite(a) and np.isfinite(b) and abs(a - b) < tol, (a, b)


def box_points(ax, pos, v, color, w=0.7):
    """Bar = mean over wells, error bar = s.e.m. Every bar of these panels has more than 10 wells, so no dots are
    drawn. Returns the number of wells below YLO (for the stats table only)."""
    v = np.asarray(v, float); assert len(v) > 10, len(v)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    ax.bar(pos, m, width=w, color=color, yerr=se, capsize=2, error_kw=dict(lw=0.8), zorder=2)
    ax._tops = getattr(ax, "_tops", []) + [max(m + se, 0)]
    return int((v < YLO).sum())


def brackets(ax, ps, ref=0):
    """P value (paired Wilcoxon signed-rank against Devo) above a line from the Devo bar to each compared bar."""
    top = max(ax._tops); st = 0.11 * (top - min(0, ax.get_ylim()[0]))
    for k, (i, p) in enumerate(ps):
        y = top + st * (0.6 + k); ax.plot([ref, i], [y, y], lw=0.6, c="k")
        ax.text((ref + i) / 2, y, f"P = {p:.1e}", ha="center", va="bottom", fontsize=6.5)


def style_ax(ax, labels):
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.axhline(0, c="k", lw=0.6, zorder=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def paired(a, b):
    """a, b: Series indexed by well. Two-sided Wilcoxon signed-rank test on the per-well differences."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    x = (j.a - j.b).to_numpy()
    return dict(n=len(x), median_diff=np.median(x), pct_higher=100 * (x > 0).mean(), wilcoxon_p=wilcoxon(x).pvalue)


def save(fig, figure, name, dpi=300):
    fig.savefig(out(figure, f"{name}.pdf"), transparent=True, dpi=dpi)   # dpi = resolution of the rasterized layers
    plt.close(fig)


# =============================================================================================== Figure 4B
def panel_4b():
    d = pd.read_csv(B + "ot_pairing/morph/results/scores_deployed.csv")
    c = pd.read_csv(B + "morph_dose/deployed_copy/results/scores_deployed_copy.csv")
    runs = ["random_s42", "random_s7", "random_s13"]
    dv = d[d.run.isin(runs)]
    assert dv.groupby("run").size().reindex(runs).eq(162).all()
    cls = d[d.run == "nulls"].drop_duplicates(KEY).set_index(KEY)["class"]
    devo = dv.groupby(KEY).resp_r2.mean()
    st = c[c.arm.isin(["STATE s42", "STATE s7", "STATE s13"])]
    assert st.groupby(KEY).size().eq(3).all() and len(st.groupby(KEY)) == 162
    state = st.groupby(KEY).resp_r2.mean()
    addk = d[(d.run == "nulls") & (d.arm == "additive x k")].set_index(KEY).resp_r2
    addk_c = c[c.arm == "additive x k"].set_index(KEY).resp_r2
    assert np.allclose(addk.sort_index(), addk_c.sort_index())
    copy = c[c.arm == "nearest-dose copy"].set_index(KEY).resp_r2
    arms = {"Devo": devo, "STATE": state, "Additive": addk, "1-NN dose": copy}
    # asserts against the source summaries
    med = pd.read_csv(B + "ot_pairing/morph/results/medians.csv").set_index(["run", "cls"]).resp_r2
    cm = pd.read_csv(B + "morph_dose/deployed_copy/results/medians.csv").set_index(["cls", "subset", "method"]).resp_r2
    for k in ("known_set", "new_set"):
        idx = cls.index[cls == k]
        close(devo.loc[idx].median(), med[("random_seedmean", k)])
        close(addk.loc[idx].median(), med[("null:additive x k", k)])
        close(state.loc[idx].median(), cm[(k, "all wells", "STATE seed-mean")])
    close(copy.median(), cm[("known_set", "copy-defined wells", "nearest-dose copy")])
    assert copy.index.isin(cls.index[cls == "known_set"]).all() and len(copy) == 111
    # check paired() against the stored test of the Devo rows that this table carries itself
    sy = c[c.arm.isin(["Devo s42", "Devo s7", "Devo s13"])].groupby(KEY).resp_r2.mean()
    cp = pd.read_csv(B + "morph_dose/deployed_copy/results/paired.csv")
    ref = cp[(cp.cls == "known_set") & (cp.model == "Devo seed-mean") & (cp.other == "nearest-dose copy") & (cp.metric == "resp_r2")].iloc[0]
    chk = paired(sy, copy); close(chk["median_diff"], ref.median_diff); close(chk["wilcoxon_p"], ref.wilcoxon_p, 1e-12)

    rows, drops = [], []
    fig, axs = plt.subplots(1, 2, figsize=(2.6, 2.6), sharey=True, gridspec_kw=dict(width_ratios=[4, 3]))
    for ax, k, title, names in ((axs[0], "known_set", "Known sets,\nnew doses", list(arms)),
                                (axs[1], "new_set", "New sets\n", ["Devo", "STATE", "Additive"])):
        idx = cls.index[cls == k]
        for i, a in enumerate(names):
            v = arms[a].reindex(idx).dropna()
            nd = box_points(ax, i, v.values, COL[a])
            rows.append(dict(panel="4B", stratum=k, arm=a, n=len(v), median=v.median(), mean=v.mean(), n_below_axis=nd))
        n = len(idx)
        ax.set_title(f"{title.rstrip()}\n(n = {n})" if k == "known_set" else f"New sets\n(n = {n})\n")
        style_ax(ax, names)
        ps = []
        for o in names[1:]:
            p = paired(arms["Devo"].reindex(idx), arms[o].reindex(idx)); ps.append((names.index(o), p["wilcoxon_p"]))
            rows.append(dict(panel="4B", stratum=k, arm=f"Devo − {o}", **p))
        brackets(ax, ps)
        if k == "known_set":
            p = paired(state.reindex(idx), copy)
            rows.append(dict(panel="4B", stratum=k, arm="STATE − 1-NN dose", **p))
            v = devo.reindex(copy.index)
            rows.append(dict(panel="4B", stratum=k + " (copy-defined)", arm="Devo", n=len(v), median=v.median()))
            v = state.reindex(copy.index)
            rows.append(dict(panel="4B", stratum=k + " (copy-defined)", arm="STATE", n=len(v), median=v.median()))
            v = addk.reindex(copy.index)
            rows.append(dict(panel="4B", stratum=k + " (copy-defined)", arm="Additive", n=len(v), median=v.median()))
    for s in (42, 7, 13):
        rows.append(dict(panel="4B", stratum="per-seed check", arm=f"Devo random_s{s} known/new",
                         median=med[(f"random_s{s}", "known_set")], n=122,
                         median_diff=med[(f"random_s{s}", "new_set")]))
    axs[0].set_ylabel("Response R² (mean over wells)"); axs[0].set_yticks([0, 0.5, 1.0])
    fig.tight_layout(); save(fig, "Figure4", "fig4b_response_r2")
    return rows


# =============================================================================================== Figure S10C
def panel_s10c():
    d = pd.read_csv(B + "morph_cv/results/scores_all.csv")
    assert set(d.seed) == {42, 7, 13}
    d = d.groupby(["arm", "cocktail", "plate", "FGF8"], as_index=False).resp_r2.mean()     # mean over seeds per well
    p = pd.read_csv(B + "morph_cv/results/paired.csv")
    p = p[(p.seed == "seed-mean") & (p.metric == "resp_r2")].set_index(["subset", "other"])
    A = {"Devo": "Devo (scratch)", "STATE": "STATE", "Additive": "additive x k"}
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(2.7, 2.1), sharey=True)
    for ax, (f, title) in zip(axs, [("FGF8+", "With FGF8"), ("FGF8-", "Without FGF8")]):
        x = d[d.FGF8 == f]
        for i, a in enumerate(A):
            v = x[x.arm == A[a]].set_index(KEY).resp_r2
            nd = box_points(ax, i, v.values, COL[a])
            rows.append(dict(panel="S10C", stratum=f, arm=a, n=len(v), median=v.median(), mean=v.mean(), n_below_axis=nd))
        dv = x[x.arm == A["Devo"]].set_index(KEY).resp_r2
        for o in ("STATE", "Additive"):
            r = p.loc[(f, A[o])]
            close(dv.median(), r.devo_median)
            close(x[x.arm == A[o]].resp_r2.median(), r.other_median)
            pp = paired(dv, x[x.arm == A[o]].set_index(KEY).resp_r2)
            close(pp["median_diff"], r.median_diff); close(pp["wilcoxon_p"], r.wilcoxon_p, 1e-12)
            rows.append(dict(panel="S10C", stratum=f, arm=f"Devo − {o}", **pp)); ax._ps = getattr(ax, "_ps", []) + [(list(A).index(o), pp["wilcoxon_p"])]
        brackets(ax, ax._ps)
        ax.set_title(f"{title}\n(n = {len(dv)})")
        style_ax(ax, list(A))
    allx = d.pivot_table(index=KEY, columns="arm", values="resp_r2")
    for a in A:
        rows.append(dict(panel="S10C", stratum="all", arm=a, n=allx[A[a]].notna().sum(), median=allx[A[a]].median()))
    for o in ("STATE", "Additive"):
        r = p.loc[("all", A[o])]
        rows.append(dict(panel="S10C", stratum="all", arm=f"Devo − {o}", n=r.n, median_diff=r.median_diff,
                         pct_higher=100 * r.frac_devo_higher, wilcoxon_p=r.wilcoxon_p))
    axs[0].set_ylabel("Response R²\n(mean over wells)"); axs[0].set_yticks([0, 0.5, 1.0])
    fig.tight_layout(); save(fig, "FigureS10", "figS10c_leave_factor_set_out")
    return rows


# =============================================================================================== Figure 4C and S10E
def panel_4c():
    # m3_rescore/ = marker-program scores that include the Devo runs random_s42/s7/s13; morphogen/ = the earlier table of
    # the same scoring script, used below to check that the STATE columns are unchanged
    w = pd.read_csv(B + "m3_rescore/m3_per_well_scores.csv")
    cor = pd.read_csv(B + "m3_rescore/m3_program_correlations.csv")
    old = pd.read_csv(B + "morphogen/m3_program_correlations.csv")
    old = old[old.background == "all"].set_index(["program", "method"]).pearson
    cor = cor[cor.background == "all"].set_index(["program", "method"]).pearson
    P = [("RA_targets", "RA targets"), ("posterior", "Posterior (HOX)"), ("anterior", "Anterior (FOXG1, SIX3)")]
    rows = []
    fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.2))
    for ax, (pg, title) in zip(axs, P):
        x = w[w.program == pg]
        assert len(x) == 162
        m, dv = x.measured_delta.to_numpy(), x["Devo random s42_delta"].to_numpy()
        ax.scatter(m, dv, s=6, c=COL["Devo"], lw=0, alpha=0.8, rasterized=True)
        lo, hi = min(m.min(), dv.min()), max(m.max(), dv.max())
        ax.plot([lo, hi], [lo, hi], ls="--", c="0.6", lw=0.6)
        r = {}
        for lab, meth in (("Devo", "Devo random"), ("STATE", "STATE")):
            vals = [cor[(pg, f"{meth} s{s}")] for s in (42, 7, 13)]
            for s, v in zip((42, 7, 13), vals):     # the stored r equals np.corrcoef on the per-well table
                close(v, np.corrcoef(m, x[f"{meth} s{s}_delta"])[0, 1], 1e-6)
            if meth != "Devo random":            # unchanged columns: equal to the earlier table
                for s, v in zip((42, 7, 13), vals):
                    close(v, old[(pg, f"{meth} s{s}")], 1e-6)
            r[lab] = np.mean(vals)
            rows.append(dict(panel="4C/S10E", stratum=pg, arm=f"{lab} r (s42/s7/s13)", n=162, median=r[lab],
                             note="/".join(f"{v:.3f}" for v in vals)))
        r["Additive"] = cor[(pg, "additive")]
        close(r["Additive"], np.corrcoef(m, x.additive_delta)[0, 1], 1e-6)
        rows.append(dict(panel="4C/S10E", stratum=pg, arm="Additive r", n=162, median=r["Additive"]))
        rows.append(dict(panel="4C/S10E", stratum=pg, arm="split-half ceiling r", n=162, median=cor[(pg, "split-half ceiling")]))
        ax.text(0.03, 0.97, f"r Devo {r['Devo']:.2f}\nr STATE {r['STATE']:.2f}\nr Additive {r['Additive']:.2f}",
                transform=ax.transAxes, va="top", fontsize=7)
        ax.set_title(title); ax.set_xlabel("Measured Δ program score")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("Predicted Δ (Devo)")
    fig.tight_layout(); save(fig, "Figure4", "fig4c_marker_programs")
    return rows


# =============================================================================================== Figure S10B
def panel_s10b():
    d = pd.read_csv(B + "morph_bg/results/scores_all.csv")
    K = ["direction", "cocktail", "plate"]
    p = pd.read_csv(B + "morph_bg/results/paired.csv")
    p = p[(p.seed == "seed-mean") & (p.metric == "resp_r2") & (p.subset == "all")].set_index(["direction", "other"])
    A = {"Devo": "Devo (scratch)", "STATE": "STATE", "Additive": "additive x k", "Copy background": "background-blind"}
    devo = d[d.arm == A["Devo"]].groupby(K).resp_r2.mean()                 # seed-mean
    one = d[d.seed == 42]                                                   # STATE: seed 42; the baselines do not depend on the seed
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(3.2, 2.8), sharey=True)
    for ax, (dr, title) in zip(axs, [("ASCL1_to_NGN2", "iGABA to iGlut"), ("NGN2_to_ASCL1", "iGlut to iGABA")]):
        for i, a in enumerate(A):
            v = devo.loc[dr] if a == "Devo" else one[(one.direction == dr) & (one.arm == A[a])].set_index(["cocktail", "plate"]).resp_r2
            nd = box_points(ax, i, v.values, COL[a])
            rows.append(dict(panel="S10B", stratum=dr, arm=a, n=len(v), median=v.median(), mean=v.mean(), n_below_axis=nd))
        for o in ("STATE", "Additive", "Copy background"):
            r = p.loc[(dr, A[o])]
            close(devo.loc[dr].median(), r.devo_median)
            rows.append(dict(panel="S10B", stratum=dr, arm=f"Devo − {o}", n=r.n, median_diff=r.median_diff,
                             pct_higher=100 * r.frac_devo_higher, wilcoxon_p=r.wilcoxon_p)); ax._ps = getattr(ax, "_ps", []) + [(list(A).index(o), r.wilcoxon_p)]
        brackets(ax, ax._ps)
        ax.set_title(f"{title}\n(n = {len(devo.loc[dr])})")
        style_ax(ax, list(A))
    axs[0].set_ylabel("Response R² (mean over wells)\ncocktail trained in other background")
    fig.tight_layout(); save(fig, "FigureS10", "figS10b_induction_background")
    return rows


# =============================================================================================== Figure S10F
def panel_s10f():
    med = pd.read_csv(B + "morph_dose/results/medians.csv")
    med = med[med.stratum == "all"].set_index(["case", "method"]).resp_r2
    p = pd.read_csv(B + "morph_dose/results/paired.csv")
    p = p[(p.stratum == "all") & (p.metric == "resp_r2") & (p.devo == "Devo gene cont seed-mean")].set_index(["case", "other"])
    A = {"Devo": None, "STATE": "STATE s42", "1-NN dose": "nearest-dose copy", "Additive": "additive x k"}
    cases = [("ra100", "RA:100", "RA 100"), ("shh150", "SHH:150", "SHH 150"), ("shh500", "SHH:500", "SHH 500")]
    rows = []
    fig, ax = plt.subplots(figsize=(3.6, 1.9))
    gap, ticks, labs = 5, [], []
    for g, (tag, case, title) in enumerate(cases):
        d = pd.read_csv(B + f"morph_dose/results/scores_{tag}.csv")
        dv = d[d.arm.isin([f"Devo gene s{s} cont" for s in (42, 7, 13)])]
        assert dv.groupby(KEY).size().eq(3).all()
        devo = dv.groupby(KEY).resp_r2.mean()
        close(devo.median(), med[(case, "Devo gene cont seed-mean")])
        x0 = g * gap
        for i, a in enumerate(A):
            v = devo if a == "Devo" else d[d.arm == A[a]].set_index(KEY).resp_r2
            if a != "Devo":
                close(v.median(), med[(case, A[a])])
            nd = box_points(ax, x0 + i, v.values, COL[a])
            rows.append(dict(panel="S10F", stratum=case, arm=a, n=len(v), median=v.median(), mean=v.mean(), n_below_axis=nd))
        ce = med[(case, "ceiling")]
        rows.append(dict(panel="S10F", stratum=case, arm="replicate ceiling (median)", n=len(devo), median=ce))
        for o in ("STATE", "1-NN dose", "Additive"):
            r = p.loc[(case, A[o])]
            rows.append(dict(panel="S10F", stratum=case, arm=f"Devo − {o}", n=r.n, median_diff=r.median_diff,
                             pct_higher=r.pct_devo_higher, wilcoxon_p=r.wilcoxon_p))
        ticks.append(x0 + 1.5); labs.append(f"{title}\n(n = {len(devo)})")
    for o in ("STATE", "1-NN dose", "Additive"):
        r = p.loc[("pooled", A[o])]
        rows.append(dict(panel="S10F", stratum="pooled", arm=f"Devo − {o}", n=r.n, median_diff=r.median_diff,
                         pct_higher=r.pct_devo_higher, wilcoxon_p=r.wilcoxon_p))
    ax.set_xticks(ticks); ax.set_xticklabels(labs)
    ax.set_xlim(-0.7, (len(cases) - 1) * gap + 3.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[a], label=a) for a in A]
    ax.legend(handles=h, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handletextpad=0.4,
              columnspacing=0.8, borderaxespad=0.2)
    ax.set_ylabel("Response R²\n(mean over wells)"); ax.set_yticks([0, 0.5, 1.0])
    fig.tight_layout(); save(fig, "FigureS10", "figS10f_unseen_dose")
    return rows


# =============================================================================================== Figure S10D
def panel_s10d():
    rng = np.random.default_rng(0)                    # x jitter of the dots
    t = pd.read_csv(B + "morphogen/m3_realdata_factor_association.csv")
    t = t[t.background == "all"]
    w = pd.read_csv(B + "morphogen/m3_realdata_all_wells.csv")
    assert len(w) == 282
    progs = [("RA_targets", "RA targets"), ("posterior", "Posterior"), ("anterior", "Anterior")]
    facs = ["BMP4", "CHIR", "FGF8", "RA", "SHH", "XAV"]
    T = t.pivot_table(index="program", columns="factor", values="t").loc[[p for p, _ in progs], facs]
    rows = []
    fig = plt.figure(figsize=(6.8, 2.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.3, 0.45, 1, 1, 1], wspace=0.75)
    ax = fig.add_subplot(gs[0])
    vm = 16
    im = ax.pcolormesh(np.clip(T.values, -vm, vm), cmap="RdBu_r", vmin=-vm, vmax=vm, rasterized=True)
    for (i, j), v in np.ndenumerate(T.values):
        ax.text(j + 0.5, i + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                color="w" if abs(v) > 9 else "k")
    ax.set_xticks(np.arange(len(facs)) + 0.5); ax.set_xticklabels(facs, rotation=90)
    ax.set_yticks(np.arange(len(progs)) + 0.5); ax.set_yticklabels([l for _, l in progs])
    ax.invert_yaxis(); ax.set_title("Factor effect on program\n(t, plate fixed effects)")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("t", fontsize=7); cb.set_ticks([-vm, vm]); cb.ax.tick_params(labelsize=6)
    for sp in ax.spines.values(): sp.set_visible(True)
    for (p, f), r in t.set_index(["program", "factor"]).iterrows():
        if p in T.index:
            rows.append(dict(panel="S10D", stratum=p, arm=f"{f} t", n=r.n_wells, median=r.t, note=f"coef {r.coef_presence:.3f}"))
    for g, (p, f, lab) in enumerate((("RA_targets", "RA", "RA targets"), ("posterior", "RA", "Posterior"),
                                      ("anterior", "XAV", "Anterior"))):
        ax = fig.add_subplot(gs[g + 2])
        on = w[f] > 0
        yc = w[p] - w.groupby("plate")[p].transform("mean")      # plate-centred (plate fixed effect, as in the t model)
        for i, (m, c) in enumerate(((~on, "#9aa3ab"), (on, COL["Devo"]))):
            v = yc[m].to_numpy()
            st = cbook.boxplot_stats(v, whis=1.5)[0]
            art = ax.bxp([st], positions=[i], widths=0.6, showfliers=False, manage_ticks=False, patch_artist=True,
                         boxprops=dict(lw=0.7, facecolor="none", edgecolor="k"), medianprops=dict(color="k", lw=1.2),
                         whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
            ax.scatter(i + rng.uniform(-0.19, 0.19, len(v)), v, s=1.5, c="k", alpha=0.65, lw=0, rasterized=True, zorder=3)
            rows.append(dict(panel="S10D", stratum=p, arm=f"{f}{'+' if i else '−'} wells", n=len(v), median=np.median(v)))
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"{f}−", f"{f}+"])
        ax.set_xlim(-0.6, 1.6); ax.axhline(0, c="0.8", lw=0.5, zorder=0)
        tv = T.loc[p, f]
        ax.set_title(f"{lab}\n(t = {tv:.1f})")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        if g == 0:
            ax.set_ylabel("Measured Δ program score\n(plate-centred)")
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.2, top=0.8)
    save(fig, "FigureS10", "figS10d_realdata_factor_programs", dpi=900)
    return rows


PANELS = {"4B": ("Figure4", panel_4b), "4C": ("Figure4", panel_4c), "S10B": ("FigureS10", panel_s10b),
          "S10C": ("FigureS10", panel_s10c), "S10D": ("FigureS10", panel_s10d), "S10F": ("FigureS10", panel_s10f)}

if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    want = sys.argv[1:] or list(PANELS)
    assert set(want) <= set(PANELS), f"panels: {list(PANELS)}"
    for name in want:
        figure, fn = PANELS[name]
        s = pd.DataFrame(fn())
        s.to_csv(out(figure, f"stats_{name}.csv"), index=False)
        print(f"\n===== {name}"); print(s.round(4).to_string(index=False))
    print("FIG4_MORPH_DONE")
