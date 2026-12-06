# Source this file at the top of every shell script under pipeline/ :
#     source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"      (adjust the number of ../ to the depth of the script)
# It defines the locations that the pipeline uses. Set a variable before sourcing to override its default.
#
#   DEVO_PAPER_REPO   root of this repository
#   DEVO_PAPER_DATA   downloaded public data sets                      (default: <repo>/data)
#   DEVO_PAPER_WORK   intermediate files, checkpoints and predictions  (default: <repo>/work)
#   DEVO_PKG          checkout of the Devo package (training and inference entry points); no default.
#                     The page of each group names the branch and commit; the aging and lung groups use another
#                     branch than the other groups.
# Variables for third-party environments (STATE_BIN, CELLFLOW_PY, ...) are described in the page of the group that uses them.
export DEVO_PAPER_REPO="${DEVO_PAPER_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export DEVO_PAPER_DATA="${DEVO_PAPER_DATA:-$DEVO_PAPER_REPO/data}"
export DEVO_PAPER_WORK="${DEVO_PAPER_WORK:-$DEVO_PAPER_REPO/work}"
export PYTHONPATH="$DEVO_PAPER_REPO/code${PYTHONPATH:+:$PYTHONPATH}"
