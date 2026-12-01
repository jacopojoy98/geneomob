#!/usr/bin/env bash
# Quick transfer experiment: fine-tune the whole source model vs only its last
# linear layer, on the same target budgets. One seed, few epochs, smaller
# corpora: a rough look in minutes, not a result for the paper.
#
#   ./run_lastlayer.sh                      # similarity + travel time
#   TASKS=similarity ./run_lastlayer.sh     # faster: similarity only
#   CFG=results7/search/best.toml ./run_lastlayer.sh
#   DEVICE=cpu ./run_lastlayer.sh           # override the config's device
#
# Data paths: the same DATA_* variables as run_experiments.sh.
set -uo pipefail

export DATA_PORTO=${DATA_PORTO:-$HOME/data/Porto/train.csv}
export DATA_TDRIVE=${DATA_TDRIVE:-$HOME/data/TDrive/release/taxi_log_2008_by_id}
export DATA_GEOLIFE=${DATA_GEOLIFE:-$HOME/data/Geolife/Data}

N_EXP=${N_EXP:-7}
if [ -z "${CFG:-}" ]; then
    CFG=geomob.toml
    [ -f "results${N_EXP}/search/best.toml" ] && CFG="results${N_EXP}/search/best.toml"
fi
TASKS=${TASKS:-"similarity eta"}
OUT=${OUT:-results_lastlayer}
FIG=${FIG:-figures/lastlayer}
mkdir -p "$OUT" "$FIG"

DATASETS=()
for d in tdrive porto geolife; do
    v=DATA_${d^^}
    if [ -e "${!v}" ]; then DATASETS+=("$d"); else echo "!! $d not found at ${!v}: skipped"; fi
done
[ ${#DATASETS[@]} -ge 2 ] || { echo "need at least two datasets"; exit 1; }
echo "config: $CFG   datasets: ${DATASETS[*]}   tasks: $TASKS"

start=$(date +%s)
python -m geomob.cli transfer_suite --config "$CFG" \
    --datasets "${DATASETS[@]}" --tasks $TASKS \
    --ft-layers both \
    --seeds 0 --epochs 2 --ft-epochs 2 --min-steps 50 \
    --fractions 50 200 --calib-n 50 \
    --max-traj 3000 --n-test 500 \
    --no-scratch --no-diagnostics --no-multi-source --no-search --ablations none \
    ${DEVICE:+--device "$DEVICE"} \
    --out "$OUT/transfer_lastlayer.json" 2>&1 | tee "$OUT/transfer_lastlayer.log"
status=${PIPESTATUS[0]}

python -m geomob.figures "$OUT/transfer_lastlayer.json" -o "$FIG" 2>&1 | tail -5
echo "done in $(( ($(date +%s) - start) / 60 )) min (exit $status)"
echo "figures: $FIG/fig_transfer_suite_<task>.pdf   console summary: $OUT/transfer_lastlayer.log"
exit $status
