"""Locations of the morphogen pipeline (helper module, imported by every script of pipeline/morphogen).

All values are strings. The folder <work>/morphogen mirrors source_data/morphogen: a scorer that writes
<work>/morphogen/<x>/results/<table>.csv produces the table stored as source_data/morphogen/<x>/results/<table>.csv.

Inputs:  the environment variables DEVO_PAPER_DATA and DEVO_PAPER_WORK (through code/common/paths.py).
Outputs: none.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA, WORK  # noqa: E402

PIPE = str(Path(__file__).resolve().parents[1])   # pipeline/morphogen
LIB = PIPE + "/lib"
SCORING = PIPE + "/scoring"
CONFIGS = PIPE + "/configs"

# downloaded data
RAW_H5AD = str(DATA / "morphogen" / "induced_neurons_morph.h5ad")   # raw counts, 711,338 cells x 62,710 genes
META = str(DATA / "morphogen" / "morphogen_adata_meta.csv")         # one row per cell: morphogen, sample, ...

# intermediates
M = str(WORK / "morphogen")
DS = M + "/datasets"          # gene panels, processed matrices, condition tables, deployed zarrs; the launchers
                              # make it the `../datasets` folder of the Devo data loader
F4 = M + "/design"            # strength table of Figure S10A, scores of the runs of the first launchers (panelB_model_arms.csv)
R2 = M + "/deployed"          # runs on the deployed split made with the first launchers (Devo, STATE, CellFlow)
OTM = M + "/ot_pairing/morph" # deployed split: random and OT pairing, the Devo runs random_s*, ot_s*, lat_*
CV = M + "/morph_cv"          # leave-factor-set-out folds
BG = M + "/morph_bg"          # induction-background transfer
DOSE = M + "/morph_dose"      # unseen dose level
DEPCOPY = DOSE + "/deployed_copy"
M3 = M + "/morphogen"         # marker programs; training cocktail list; cocktail classes
M3R = M + "/m3_rescore"       # marker programs with the Devo runs random_s*
