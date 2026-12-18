#!/usr/bin/env bash
# Exact commands of every experiment reported in the paper (run on Kaggle, 2 x Tesla T4).
# Run them one at a time; each writes a new output folder. Times are wall-clock on 2 x T4.
# Note: on Kaggle the commands were run as  !python -u /kaggle/input/<dataset>/mtds_gnn_rl_final.py ...
set -euo pipefail
cd "$(dirname "$0")/.."
PY="python -u mtds_gnn_rl_final.py"
FAM=er,ba,ws,rgg,plc,grid,tri,hex
MAIN=200,500,1000,2000,5000
CMD="${1:-help}"

case "$CMD" in
# ---------------- training (150 min each) ----------------
train_seed0)      $PY --profile paper --train-minutes 150 --seed 0   --multi-gpu actor_learner --no-bench --no-ablation --outdir runs/train_seed0 ;;
train_seed42)     $PY --profile paper --train-minutes 150 --seed 42  --multi-gpu actor_learner --no-bench --no-ablation --outdir runs/train_seed42 ;;
train_seed123)    $PY --profile paper --train-minutes 150 --seed 123 --multi-gpu actor_learner --no-bench --no-ablation --outdir runs/train_seed123 ;;
train_no_shaping) $PY --profile paper --train-minutes 150 --seed 0 --shaping 0 --multi-gpu actor_learner --no-bench --no-ablation --outdir runs/train_seed0_no_shaping ;;

# ---------------- main benchmark (n = 200..5000) ----------------
main_seed0)        $PY --profile paper --no-train --load checkpoints/seed0.pt --families $FAM --sizes $MAIN --seeds 3 --no-ablation --outdir runs/main_seed0 ;;
main_equaltime)    $PY --profile paper --no-train --load checkpoints/seed0.pt --families $FAM --sizes $MAIN --seeds 3 --ls-seconds 15 --no-exact --no-lp --no-ablation --outdir runs/main_seed0_equaltime_ils15 ;;
main_seed42)       $PY --profile paper --no-train --load checkpoints/seed42.pt  --families $FAM --sizes $MAIN --seeds 3 --no-exact --no-lp --no-ablation --outdir runs/main_seed42 ;;
main_seed123)      $PY --profile paper --no-train --load checkpoints/seed123.pt --families $FAM --sizes $MAIN --seeds 3 --no-exact --no-lp --no-ablation --outdir runs/main_seed123 ;;
main_no_shaping)   $PY --profile paper --no-train --load checkpoints/seed0_no_shaping.pt --families $FAM --sizes $MAIN --seeds 3 --no-exact --no-lp --no-ablation --outdir runs/main_seed0_no_shaping ;;

# ---------------- large benchmark (n = 10k..50k) ----------------
large_seed0)       $PY --profile paper --no-train --load checkpoints/seed0.pt --families $FAM --sizes 10000,20000,50000 --seeds 3 --no-exact --outdir runs/large_seed0 ;;
large_equal_10k)   $PY --profile paper --no-train --load checkpoints/seed0.pt --families $FAM --sizes 10000 --seeds 3 --ls-seconds 35  --rollouts 1 --no-exact --no-lp --no-ablation --outdir runs/large_equaltime_10k ;;
large_equal_20k)   $PY --profile paper --no-train --load checkpoints/seed0.pt --families $FAM --sizes 20000 --seeds 3 --ls-seconds 75  --rollouts 1 --no-exact --no-lp --no-ablation --outdir runs/large_equaltime_20k ;;
large_equal_50k)   $PY --profile paper --no-train --load checkpoints/seed0.pt --families $FAM --sizes 50000 --seeds 3 --ls-seconds 120 --rollouts 1 --no-exact --no-lp --no-ablation --outdir runs/large_equaltime_50k ;;

*) echo "usage: $0 <run>"; grep -E '^[a-z_0-9]+\)' "$0" | sed 's/).*//; s/^/  /'; exit 1 ;;
esac
