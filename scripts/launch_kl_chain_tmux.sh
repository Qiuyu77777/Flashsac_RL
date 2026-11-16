#!/usr/bin/env bash
# Always launch / resume the KL full chain inside a detached tmux session.
# Survives SSH/Cursor disconnect; harder for accidental parent-shell SIGTERM.
#
# Usage:
#   bash scripts/launch_kl_chain_tmux.sh                 # resume default
#   FROM_METHOD=kl_hybrid bash scripts/launch_kl_chain_tmux.sh
#   CUDA_VISIBLE_DEVICES=0 bash scripts/launch_kl_chain_tmux.sh
#
# Attach:  tmux attach -t kl_chain
# Status:  tmux ls | grep kl_chain
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SESSION="${TMUX_SESSION:-kl_chain}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
GROUP="${GROUP_NAME:-sched_actor_opt_1m}"
FROM="${FROM_METHOD:-kl_adaptive}"
STEPS="${ACTOR_OPT_STEPS:-1000000}"

mkdir -p "runs/$GROUP/summary"
LOG="runs/$GROUP/summary/kl_full_chain_nohup.out"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already running. Attach with: tmux attach -t $SESSION"
  tmux list-panes -t "$SESSION" -F 'pane_pid=#{pane_pid} cmd=#{pane_current_command}'
  exit 0
fi

CMD=$(cat <<EOF
export CUDA_VISIBLE_DEVICES=$GPU
export GROUP_NAME=$GROUP
export FROM_METHOD=$FROM
export ACTOR_OPT_STEPS=$STEPS
cd "$ROOT"
bash scripts/run_kl_improvements_then_multiseed.sh 2>&1 | tee -a "$LOG"
echo EXIT=\$? | tee -a "$LOG"
EOF
)

tmux new-session -d -s "$SESSION" -c "$ROOT" "$CMD"
echo "Started detached tmux session: $SESSION"
echo "  GPU=$GPU GROUP=$GROUP FROM=$FROM STEPS=$STEPS"
echo "  Attach: tmux attach -t $SESSION"
echo "  Log:    $LOG"
sleep 2
tmux ls | grep "$SESSION" || true
ps aux | grep -E 'run_kl_improvements_then|run_actor_opt_1m' | grep -v grep | head -5 || true
