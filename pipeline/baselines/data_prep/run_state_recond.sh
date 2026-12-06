#!/bin/bash
# Step 3 of methods/2_10_baselines_state.md: write the conditioning of the benchmark STATE arms.
# What it does: calls state_recondition.py on a copy of a random-pair build. Target-only labels ("to_<stage>"),
#               one feature per label (the aligned developmental time u of the target stage), no validation split.
#   STV=expr|se            which build (expr: <state_data>/state_xsp_rp, se: <state_data>/state_se_rp)
#   STATE_COND_MODE=tgt    default here, the setting of the benchmark arms (src adds the source u and the difference)
# Inputs:  the build of step 1 (expr) or step 2 (se), work/embryo/zarr/ (stage names), configs/stage_U_label_v2_alltime.tsv
# Outputs: <state_data>/state_<STV>_nc_tgt/data/{dev.h5ad, pert_features.pt, config.toml}
# Resources of the original run: CPU only, 4 CPUs, 64 GB requested, 3 h limit.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/state_env.sh"
: "${STV:?set STV=expr or STV=se}"
export STATE_COND_MODE="${STATE_COND_MODE:-tgt}"
export BASE_SHARED_U=1 BASE_SRC_COND=1
if [ "$STV" = expr ]; then SRC="${STATE_RP_BUILD:-$SD/state_xsp_rp}"; else SRC="${STATE_RP_BUILD:-$SD/state_se_rp}"; fi
# state_recondition.py reads <build>/data/config.toml; make_state_xsp.py and make_state_se.py write config.toml one
# level higher. In the original tree the build had been moved by hand into an arm folder that held the file under
# data/. This copy replaces that manual step and does not change the content of the file.
[ -f "$SRC/data/config.toml" ] || cp "$SRC/config.toml" "$SRC/data/config.toml"
$ST_PY "$HERE/state_recondition.py" "$SRC" "$SD/state_${STV}_nc_${STATE_COND_MODE}"
