#!/usr/bin/env bash
# Control plane for ac_fixed_3seed_scheduler.py
set -euo pipefail
cd /data/jhy2/FlashSAC
ROOT=/data/jhy2/FlashSAC
STATE_DIR="$ROOT/runs/sched_ac_fixed_1m/_scheduler"
PID_FILE="$STATE_DIR/scheduler.pid"
WATCH_PID_FILE="$STATE_DIR/watchdog.pid"
STOP_FLAG="$STATE_DIR/STOP"
LOG_FILE="$STATE_DIR/scheduler.log"
PY="$ROOT/.venv/bin/python"

mkdir -p "$STATE_DIR" logs

usage() {
  cat <<EOF
Usage: $0 {dry-run|start|status|logs|pause|resume|stop|report|requeue}

  dry-run          Init/rebuild queue + print GPU/commands (no train)
  start            Background watchdog+scheduler (auto-restarts on crash;
                   survives logout; does NOT survive machine reboot unless
                   you add a @reboot cron — see scripts note)
  status           Queue + GPU snapshot
  logs             Tail scheduler.log
  pause            Pause launching new jobs (running job continues)
  resume           Clear pause flag (does NOT auto-retry failed)
  stop             Stop watchdog+scheduler (does NOT kill training)
  report           Generate CSV/MD from current complete jobs
  requeue JOB_ID   failed/needs_review -> pending (manual only)
EOF
}

_is_alive() {
  local f="$1"
  [[ -f "$f" ]] && kill -0 "$(cat "$f")" 2>/dev/null
}

start_watchdog() {
  if _is_alive "$WATCH_PID_FILE"; then
    echo "Watchdog already running pid=$(cat "$WATCH_PID_FILE")"
    return 0
  fi
  if [[ ! -f "$STATE_DIR/queue_state.json" ]]; then
    "$PY" scripts/ac_fixed_3seed_scheduler.py dry-run --reinit
  fi
  rm -f "$STOP_FLAG"
  export AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK="${AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK:-1}"
  export AC_SCHED_CHAIN_LAUNCH="${AC_SCHED_CHAIN_LAUNCH:-1}"
  export AC_SCHED_ALLOW_COLOCATE="${AC_SCHED_ALLOW_COLOCATE:-1}"
  export AC_SCHED_MIN_FREE_MIB="${AC_SCHED_MIN_FREE_MIB:-6000}"
  export AC_SCHED_POLL_SEC="${AC_SCHED_POLL_SEC:-15}"
  # Watchdog: restart scheduler if it exits unexpectedly (code bug, kill -9, etc.).
  # Machine reboot still requires a fresh start / @reboot cron.
  nohup bash -c "
    STOP_FLAG='$STOP_FLAG'
    PID_FILE='$PID_FILE'
    LOG_FILE='$LOG_FILE'
    PY='$PY'
    export AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK='$AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK'
    export AC_SCHED_CHAIN_LAUNCH='$AC_SCHED_CHAIN_LAUNCH'
    export AC_SCHED_ALLOW_COLOCATE='$AC_SCHED_ALLOW_COLOCATE'
    export AC_SCHED_MIN_FREE_MIB='$AC_SCHED_MIN_FREE_MIB'
    export AC_SCHED_POLL_SEC='$AC_SCHED_POLL_SEC'
    while [[ ! -f \"\$STOP_FLAG\" ]]; do
      echo \"[\$(date -u +%Y-%m-%dT%H:%M:%SZ)] watchdog: launching scheduler\" >>\"\$LOG_FILE\"
      \"\$PY\" -u scripts/ac_fixed_3seed_scheduler.py run >>\"\$LOG_FILE\" 2>&1 &
      spid=\$!
      echo \$spid >\"\$PID_FILE\"
      wait \$spid
      rc=\$?
      echo \"[\$(date -u +%Y-%m-%dT%H:%M:%SZ)] watchdog: scheduler exited rc=\$rc\" >>\"\$LOG_FILE\"
      if [[ -f \"\$STOP_FLAG\" ]]; then
        break
      fi
      # Clean exit 0 = matrix done / intentional return — stop looping.
      if [[ \$rc -eq 0 ]]; then
        echo \"[\$(date -u +%Y-%m-%dT%H:%M:%SZ)] watchdog: clean exit, not restarting\" >>\"\$LOG_FILE\"
        break
      fi
      sleep 5
    done
    rm -f \"\$PID_FILE\"
  " >/dev/null 2>&1 &
  echo $! >"$WATCH_PID_FILE"
  sleep 1
  echo "Started watchdog pid=$(cat "$WATCH_PID_FILE") ALLOW_UNHEALTHY=$AC_SCHED_ALLOW_UNHEALTHY_IF_PROBE_OK CHAIN=$AC_SCHED_CHAIN_LAUNCH COLOCATE=$AC_SCHED_ALLOW_COLOCATE MIN_FREE_MIB=$AC_SCHED_MIN_FREE_MIB POLL=${AC_SCHED_POLL_SEC}s"
  echo "Scheduler pid_file=$PID_FILE (updated by watchdog)"
  echo "Log: $LOG_FILE"
  echo "Status: $0 status"
  echo "Note: after machine reboot run: $0 start"
}

cmd="${1:-}"
case "$cmd" in
  dry-run)
    "$PY" scripts/ac_fixed_3seed_scheduler.py dry-run --reinit
    ;;
  start)
    start_watchdog
    ;;
  status)
    "$PY" scripts/ac_fixed_3seed_scheduler.py status || true
    if _is_alive "$WATCH_PID_FILE"; then
      echo "watchdog_alive=yes pid=$(cat "$WATCH_PID_FILE")"
    else
      echo "watchdog_alive=no"
    fi
    if _is_alive "$PID_FILE"; then
      echo "scheduler_alive=yes pid=$(cat "$PID_FILE")"
    else
      echo "scheduler_alive=no stale_pid_file=$(cat "$PID_FILE" 2>/dev/null || echo none)"
    fi
    ;;
  logs)
    touch "$LOG_FILE"
    tail -n "${2:-80}" -f "$LOG_FILE"
    ;;
  pause)
    "$PY" scripts/ac_fixed_3seed_scheduler.py pause
    ;;
  resume)
    "$PY" scripts/ac_fixed_3seed_scheduler.py resume
    if ! _is_alive "$WATCH_PID_FILE"; then
      echo "Watchdog not running — starting..."
      exec "$0" start
    fi
    ;;
  stop)
    touch "$STOP_FLAG"
    if _is_alive "$PID_FILE"; then
      spid=$(cat "$PID_FILE")
      echo "Stopping scheduler pid=$spid (training children NOT killed)"
      kill -TERM "$spid" || true
      sleep 2
      kill -0 "$spid" 2>/dev/null && kill -KILL "$spid" || true
    fi
    if _is_alive "$WATCH_PID_FILE"; then
      wpid=$(cat "$WATCH_PID_FILE")
      echo "Stopping watchdog pid=$wpid"
      kill -TERM "$wpid" || true
      sleep 1
      kill -0 "$wpid" 2>/dev/null && kill -KILL "$wpid" || true
    fi
    rm -f "$PID_FILE" "$WATCH_PID_FILE"
    echo "Stopped"
    ;;
  report)
    "$PY" scripts/ac_fixed_3seed_scheduler.py report
    ;;
  requeue)
    job="${2:-}"
    if [[ -z "$job" ]]; then echo "usage: $0 requeue JOB_ID"; exit 1; fi
    "$PY" scripts/ac_fixed_3seed_scheduler.py requeue --job "$job"
    ;;
  *)
    usage
    exit 1
    ;;
esac
