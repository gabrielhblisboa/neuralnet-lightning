#!/bin/bash
# Runs the FastCalo comparison on this machine, without SLURM: trains and evaluates both regions
# (30 < Et < 40 GeV; barrel |eta| < 0.8 and crack 1.37 < |eta| < 1.54) of each requested model,
# then builds the comparison tables of every FastCalo model evaluated so far.
#
#   ./scripts/run_fastcalo_local.sh mlp_rings mlp kan cnn1d     (configs/fastcalo/<model>.yaml)
#
# Regions already evaluated (with metrics/folds_long.csv) are skipped, so an interrupted run
# resumes where it stopped; FORCE=1 redoes everything. Logs go to results/fastcalo_logs/.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$REPO_DIR/neuralnet-env/bin/python}"
cd "$REPO_DIR"
[ $# -ge 1 ] || { echo "usage: $0 <model> [<model> ...]   (mlp_rings, mlp, cnn1d, kan, ftt)" >&2; exit 1; }

ET_BIN=2
ETA_BINS=(0 2)          # barrel, crack
LOG_DIR=results/fastcalo_logs
mkdir -p "$LOG_DIR"
failed=()

for model in "$@"; do
    config="configs/fastcalo/$model.yaml"
    [ -f "$config" ] || { echo "ERROR: $config does not exist." >&2; failed+=("$model"); continue; }
    for eta in "${ETA_BINS[@]}"; do
        region="et${ET_BIN}_eta${eta}"
        if [ "${FORCE:-0}" != 1 ] && [ -f "results/fastcalo_$model/$region/metrics/folds_long.csv" ]; then
            echo "==> $model $region already evaluated, skipping."
            continue
        fi
        log="$LOG_DIR/${model}_${region}.log"
        echo "==> $model $region  ($(date '+%F %T'), log: $log)"
        if "$PYTHON" -m neuralnet_lightning train    --config "$config" --et-bin $ET_BIN --eta-bin "$eta" >"$log" 2>&1 \
        && "$PYTHON" -m neuralnet_lightning evaluate --config "$config" --et-bin $ET_BIN --eta-bin "$eta" >>"$log" 2>&1; then
            echo "    ok ($(date '+%F %T'))"
        else
            echo "    FAILED: see $log" >&2
            failed+=("$model/$region")
        fi
    done
done

# Compares every FastCalo model with at least one evaluated region.
names=$(for m in mlp_rings mlp cnn1d kan ftt; do [ -d "results/fastcalo_$m" ] && printf "fastcalo_%s," "$m"; done)
if [ -n "$names" ]; then
    for op in tight medium loose very_loose; do
        "$PYTHON" -m neuralnet_lightning compare --names "${names%,}" --operating-point "$op" \
            >"$LOG_DIR/compare_$op.log" 2>&1 \
            || echo "    compare ($op) FAILED: see $LOG_DIR/compare_$op.log" >&2
    done
    echo "==> Comparison in results/comparison/"
fi

if [ ${#failed[@]} -gt 0 ]; then
    echo "Failed: ${failed[*]}" >&2
    exit 1
fi
