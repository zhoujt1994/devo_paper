"""Step 3 of methods/4a_05_morphogen_marker_programs.md (check): the output of scoring/m3_marker_programs_random.py reproduces every
column and row of the output of scoring/m3_marker_programs.py (tolerance 1e-6), and has the three new columns.

Inputs:  <work>/morphogen/morphogen/m3_per_well_scores.csv, m3_program_correlations.csv; <work>/morphogen/m3_rescore/ (same names).
Outputs: none (prints; assertion errors on failure).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import numpy as np, pandas as pd
O = MP.M3
N = MP.M3R
K = ["cocktail", "plate", "program"]
a = pd.read_csv(f"{O}/m3_per_well_scores.csv").set_index(K)
b = pd.read_csv(f"{N}/m3_per_well_scores.csv").set_index(K).loc[a.index]
num = [c for c in a.columns if a[c].dtype != object]
dmax = max(float(np.nanmax(np.abs(a[c].to_numpy() - b[c].to_numpy()))) for c in num)
assert dmax < 1e-6, dmax
print(f"per-well: {len(a)} rows x {len(num)} original columns reproduced, max |diff| {dmax:.2e}")
ka = ["program", "background", "method"]
ca = pd.read_csv(f"{O}/m3_program_correlations.csv").set_index(ka)
cb = pd.read_csv(f"{N}/m3_program_correlations.csv").set_index(ka).loc[ca.index]
for c in ("pearson", "spearman", "sd_measured_delta", "sd_pred_delta", "slope_pred_on_meas"):
    d = np.nanmax(np.abs(ca[c].to_numpy() - cb[c].to_numpy()))
    assert d < 1e-6, (c, d)
print(f"correlations: {len(ca)} original rows reproduced (pearson/spearman/sd/slope < 1e-6)")
new = [c for c in b.columns if c.startswith("Devo random")]
assert len(new) == 3 and b[new].notna().all().all()
cb2 = pd.read_csv(f"{N}/m3_program_correlations.csv")
x = cb2[(cb2.background == "all") & cb2.program.isin(["RA_targets", "posterior", "anterior"])]
print(x.pivot_table(index="method", columns="program", values="pearson").round(4).to_string())
print("VALIDATE_M3_DONE")
