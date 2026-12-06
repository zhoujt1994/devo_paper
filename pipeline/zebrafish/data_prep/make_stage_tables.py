"""
Step 5 of methods/4b_01_zebrafish_atlas_and_designs.md. Stage tables of the zebrafish runs: the two stage tables of the embryo model with rows for 36, 48 and 72 hpf appended.
This script was written for this repository; the original tables were edited by hand.

  stage_U_label_v2_alltime_zscape.tsv            scalar developmental time u; zebrafish 36 / 48 / 72 hpf -> 0.53 / 0.58 / 0.64
                                                 (18 and 24 hpf are 0.44 and 0.50 in the embryo table). The same file is kept
                                                 in pipeline/zebrafish/configs/ for reference.
  GPT_embeddings_stage_alltime_zscape_UONLY.tsv  stage text embeddings; the three new rows are empty (NaN). The Devo data loader
                                                 looks every stage up in this table, but with DEVO_NO_TEXT_EMBED=1 the model uses
                                                 the u branch only. The table is valid only with DEVO_NO_TEXT_EMBED=1, which
                                                 every zebrafish run sets (training and inference).

Inputs:  $DEVO_PAPER_WORK/embryo/datasets/{stage_U_label_v2_alltime.tsv, GPT_embeddings_stage_alltime.tsv}
         (the tables that the embryo model was trained with; override the folder with ZSCAPE_EMBRYO_STAGE_TABLES)
Outputs: $DEVO_PAPER_WORK/zebrafish/data/tables/{stage_U_label_v2_alltime_zscape.tsv, GPT_embeddings_stage_alltime_zscape_UONLY.tsv}
Usage: python pipeline/zebrafish/data_prep/make_stage_tables.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os
SRC_DIR = os.environ.get('ZSCAPE_EMBRYO_STAGE_TABLES', f'{ZC.EMBRYO}/datasets'); OUT = f'{B}/data/tables'; os.makedirs(OUT, exist_ok=True)
NEW = {36: '0.53', 48: '0.58', 72: '0.64'}
u = open(f'{SRC_DIR}/stage_U_label_v2_alltime.tsv').read(); assert u.endswith('\n')
assert 'zebrafish_hours postfertilization 18\t0.44\n' in u and 'zebrafish_hours postfertilization 24\t0.5\n' in u
open(f'{OUT}/stage_U_label_v2_alltime_zscape.tsv', 'w').write(u + ''.join(f'zebrafish_hours postfertilization {h}\t{v}\n' for h, v in NEW.items()))
e = open(f'{SRC_DIR}/GPT_embeddings_stage_alltime.tsv').read(); assert e.endswith('\n')
ncol = len(e.split('\n', 1)[0].split('\t')) - 1
open(f'{OUT}/GPT_embeddings_stage_alltime_zscape_UONLY.tsv', 'w').write(e + ''.join(f'zebrafish_hours postfertilization {h}' + '\t' * ncol + '\n' for h in NEW))
print('STAGE_TABLES_DONE', ncol, 'embedding columns')
