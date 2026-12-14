#!/usr/bin/env bash
# Start / stop an unattended pipeline in the background.
#   vine (default): unattended/run_all.sh   -- the encoder arms on vine-B660
#   z790          : unattended/run_z790.sh  -- the early-fusion arms on z790 (first argument "z790")
#   vine2         : unattended/run_vine2.sh -- run 2 on vine: the z790 queue + the size controls ("vine2")
#
#   conda activate sign-env
#   bash unattended/start.sh [z790|vine2]          # start (never asks for a password)
#   (with vine2 / z790, give the same first argument to every command below, e.g. start.sh vine2 --status)
#   bash unattended/start.sh --install-autorestart # recommended: cron restarts it after a reboot, and within
#                                                  # 30 min if it ever stops before it has finished
#   bash unattended/start.sh --status              # where is it? recomputed now (also refreshes STATUS.md)
#   bash unattended/start.sh --stop                # stop everything it started, and remove the autorestart
#   bash unattended/start.sh --remove-autorestart
#   bash unattended/start.sh --force               # start again although it finished (ALL_DONE)
#   bash unattended/start.sh --no-triage           # (passed on to run_all.sh)
#
# It survives closing the terminal and logging out (nohup + setsid) and remembers the python of the active
# environment for restarts. It does not touch suspend; disable suspend once with
#   sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
# (undo when back: sudo systemctl unmask sleep.target suspend.target hibernate.target hybrid-sleep.target)
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
ROLE=vine; RUNNER=unattended/run_all.sh
case "${1:-}" in
  z790) ROLE=z790; RUNNER=unattended/run_z790.sh; shift;;
  vine2) ROLE=vine2; RUNNER=unattended/run_vine2.sh; shift;;
  vine) shift;;
esac
STATE="unattended/state/$ROLE"
if [ "$ROLE" = vine ]; then RARG=""; else RARG="$ROLE "; fi
LOGS="unattended/logs/$ROLE"
mkdir -p "$STATE" "$LOGS"
if [ "$ROLE" = vine ]; then CRON_TAG="unattended/start.sh"; else CRON_TAG="unattended/start.sh $ROLE"; fi

ACTION=start; FORCE=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --stop) ACTION=stop;;
    --status) ACTION=status;;
    --install-autorestart|--install-reboot-resume) ACTION=install;;
    --remove-autorestart|--remove-reboot-resume) ACTION=remove;;
    --force) FORCE=1;;
    --no-triage|--no-v4|--with-v4) ARGS+=("$a");;
    *) echo "unknown option: $a (see the top of unattended/start.sh)"; exit 2;;
  esac
done

# python of the training environment: the active one (remembered for restarts from cron)
if [ -n "${CONDA_PREFIX:-}" ] || [ -n "${VIRTUAL_ENV:-}" ]; then
  PY="$(command -v python)"
  echo "PY='$PY'" > "$STATE/env.sh"
fi
if [ -z "${PY:-}" ] && [ -f "$STATE/env.sh" ]; then . "$STATE/env.sh"; fi
PY="${PY:-$(command -v python)}"

running_pid() {      # the pipeline's pid: from the pid file, else by its command line
  local p=""
  [ -f "$STATE/pid" ] && p="$(cat "$STATE/pid")"
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "$p"; return 0; fi
  p="$(pgrep -o -f "$RUNNER" 2>/dev/null)"
  [ -n "$p" ] && { echo "$p"; return 0; }
  return 1
}

suspend_state() {
  if [ "$(systemctl is-enabled suspend.target 2>/dev/null)" = masked ]; then
    echo "disabled (suspend.target is masked)"
  else
    echo "NOT disabled -- run once: sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target"
  fi
}

my_cron_lines() {     # this role's lines of the crontab
  if [ "$ROLE" != vine ]; then crontab -l 2>/dev/null | grep -F "$CRON_TAG "
  else crontab -l 2>/dev/null | grep -F "unattended/start.sh" | grep -vE "unattended/start.sh (z790|vine2)"; fi
}

other_cron_lines() {
  crontab -l 2>/dev/null | grep -vxF -f <(my_cron_lines; echo "__none__")
}

autorestart_state() {
  if [ -n "$(my_cron_lines)" ]; then echo "installed (cron)"; else echo "not installed"; fi
}

remove_cron() {
  if [ -n "$(my_cron_lines)" ]; then
    other_cron_lines | crontab - && echo "autorestart removed from the crontab"
  fi
}

case "$ROLE" in
  vine) PLAN=unattended/plan.py;;
  z790) PLAN=unattended/plan_z790.py;;
  vine2) PLAN=unattended/plan_vine2.py;;
esac

live_status() {      # recomputed now from the run folders, queue and logs; also refreshes STATUS.md
  local out="$STATE/STATUS.md.live.$$" q="$STATE/queue.json" p
  {
    echo "# Unattended pipeline ($ROLE) on $(hostname) -- live status"
    echo "computed $(date '+%F %T')"
    [ -f "$STATE/ALL_DONE" ] && echo "**ALL DONE** $(cat "$STATE/ALL_DONE")"
    if p="$(running_pid)"; then echo "pipeline: running (pid $p)"; else echo "pipeline: not running"; fi
    echo "suspend: $(suspend_state)"
    echo "autorestart: $(autorestart_state)"
    echo
    echo "## Now"
    "$PY" - "$q" <<'PYEOF'
import json, sys
try:
    jobs = json.load(open(sys.argv[1]))[1:]
except Exception:
    jobs = []
print(f"- queue: {len(jobs)} job(s) waiting" + (f"; next {jobs[0].get('basename')}-{jobs[0].get('prefix')}" if jobs else ""))
PYEOF
    if [ -f "$LOGS/train.log" ]; then
      local last
      last="$(tail -c 200000 "$LOGS/train.log" | tr '\r' '\n' | grep -E 'Epoch|epoch|Training run|TRAIN' | tail -n 2)"
      [ -n "$last" ] && echo "- training log ($(date -r "$LOGS/train.log" '+%F %T')):" && echo "$last" | cut -c1-220 | sed 's/^/    /'
    fi
    [ -f "$LOGS/pipeline.log" ] && echo "- last pipeline step: $(tail -n 1 "$LOGS/pipeline.log")"
    echo
    echo "## Steps"
    for f in "$STATE"/*.done; do [ -e "$f" ] && echo "- $(basename "$f" .done): done $(cat "$f")"; done
    if [ -s "$STATE/failed_steps.txt" ]; then echo; echo "## Failed steps"; sed 's/^/- /' "$STATE/failed_steps.txt"; fi
    echo
    "$PY" "$PLAN" status 2>&1
    if [ -s "$q.failed.jsonl" ]; then
      echo; echo "## Failed training jobs (each run is tried twice)"
      "$PY" - "$q.failed.jsonl" <<'PYEOF'
import json, sys
for line in open(sys.argv[1]):
    try:
        r = json.loads(line)
        print(f"- {r['time']} {r['run']}: {r['error'][:300]}")
    except Exception:
        pass
PYEOF
    fi
    echo
    echo "Results: evaluation_phrase/auto_compare/$ROLE/compare_summary.txt"
    echo "Logs:    $LOGS/"
  } > "$out" 2>&1
  cat "$out"
  mv "$out" "$STATE/STATUS.md"
}

case "$ACTION" in
  status)
    live_status
    exit 0;;
  stop)
    remove_cron
    if p="$(running_pid)"; then
      pg="$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')"
      if [ -n "$pg" ]; then kill -TERM -- "-$pg" 2>/dev/null; else kill -TERM "$p"; fi
      sleep 10
      if kill -0 "$p" 2>/dev/null; then [ -n "$pg" ] && kill -KILL -- "-$pg" 2>/dev/null; kill -KILL "$p" 2>/dev/null; fi
      echo "stopped (process group ${pg:-$p}). Start again later with: bash unattended/start.sh ${RARG}"
    else
      echo "not running"
    fi
    exit 0;;
  install)
    if [ "$ROLE" != vine ]; then rarg="$ROLE "; else rarg=""; fi
    base="cd '$REPO' && PY='$PY' bash unattended/start.sh ${rarg}${ARGS[*]+${ARGS[*]}} >> '$REPO/$LOGS/autorestart.log' 2>&1"
    ( other_cron_lines
      echo "@reboot sleep 240; $base"
      echo "*/30 * * * * $base" ) | crontab - \
      && echo "installed in your crontab (restart after a reboot, and every 30 min if it is not running and not finished):" \
      && my_cron_lines | sed 's/^/  /' \
      && echo "(--stop removes it; or: bash unattended/start.sh ${rarg}--remove-autorestart)"
    exit 0;;
  remove)
    remove_cron
    exit 0;;
esac

if [ -f "$STATE/ALL_DONE" ] && [ $FORCE -eq 0 ]; then
  echo "the pipeline finished on $(cat "$STATE/ALL_DONE"); see $STATE/STATUS.md (--force to run it again)"
  exit 0
fi
[ $FORCE -eq 1 ] && rm -f "$STATE/ALL_DONE"
if p="$(running_pid)"; then echo "already running (pid $p): bash unattended/start.sh ${RARG}--status"; exit 0; fi
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "the python at '$PY' has no CUDA torch -- activate the training environment first (conda activate sign-env)"
  exit 1
fi

CMD=(bash "$RUNNER")
[ ${#ARGS[@]} -gt 0 ] && CMD+=("${ARGS[@]}")
echo "=== start $(date '+%F %T'): ${CMD[*]}" >> "$LOGS/console.out"
SETSID=(); command -v setsid >/dev/null 2>&1 && SETSID=(setsid)
rm -f "$STATE/pid"
PY="$PY" nohup ${SETSID[@]+"${SETSID[@]}"} "${CMD[@]}" >> "$LOGS/console.out" 2>&1 < /dev/null &
sleep 5                                            # run_all.sh writes its own pid to $STATE/pid
if p="$(running_pid)"; then
  echo "started (pid $p, python $PY)"
  echo "  suspend    : $(suspend_state)"
  echo "  autorestart: $(autorestart_state)"
  echo "  status : bash unattended/start.sh ${RARG}--status     (or cat $STATE/STATUS.md)"
  echo "  console: tail -f $LOGS/console.out"
  echo "  stop   : bash unattended/start.sh ${RARG}--stop"
else
  echo "it stopped right away -- see $LOGS/console.out:"
  tail -n 20 "$LOGS/console.out"
  exit 1
fi