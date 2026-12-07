#!/usr/bin/env bash
# Start / stop the unattended pipeline (unattended/run_all.sh) on vine-B660, in the background.
#
#   conda activate sign-env
#   bash unattended/start.sh                          # start
#   bash unattended/start.sh --install-reboot-resume  # optional: restart by itself after a reboot (crontab)
#
#   bash unattended/start.sh --status                 # where is it?  (= cat unattended/state/vine/STATUS.md)
#   bash unattended/start.sh --stop                   # stop everything it started (training included)
#   bash unattended/start.sh --remove-reboot-resume
#   bash unattended/start.sh --force                  # start again although it finished (ALL_DONE)
#   bash unattended/start.sh --no-triage              # (passed on to run_all.sh)
#
# It survives closing the terminal and logging out (nohup + setsid) and remembers the python of the active
# environment for restarts. Suspend: it blocks it with systemd-inhibit only when that needs no password
# (never asks). The reliable way, once, with sudo:
#   sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
# (undo when back: sudo systemctl unmask sleep.target suspend.target hibernate.target hybrid-sleep.target)
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
STATE="unattended/state/vine"
LOGS="unattended/logs/vine"
mkdir -p "$STATE" "$LOGS"

ACTION=start; FORCE=0; ARGS=()
for a in "$@"; do
  case "$a" in
    vine) ;;                                      # accepted for compatibility with the earlier version
    --stop) ACTION=stop;;
    --status) ACTION=status;;
    --install-reboot-resume) ACTION=install;;
    --remove-reboot-resume) ACTION=remove;;
    --force) FORCE=1;;
    --no-triage) ARGS+=("$a");;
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

running_pid() {     # the pipeline's pid: from the pid file, else by its command line
  local p=""
  [ -f "$STATE/pid" ] && p="$(cat "$STATE/pid")"
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "$p"; return 0; fi
  p="$(pgrep -o -f 'unattended/run_all.sh' 2>/dev/null)"
  [ -n "$p" ] && { echo "$p"; return 0; }
  return 1
}

suspend_state() {
  local st
  st="$(systemctl is-enabled suspend.target 2>/dev/null)"
  if [ "$st" = masked ]; then echo "disabled system-wide (suspend.target is masked)"
  else echo "NOT disabled -- run once: sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target"; fi
}

case "$ACTION" in
  status)
    if p="$(running_pid)"; then echo "running (pid $p)"; else echo "not running"; fi
    echo "suspend: $(suspend_state)"
    [ -f "$STATE/STATUS.md" ] && cat "$STATE/STATUS.md"
    exit 0;;
  stop)
    if p="$(running_pid)"; then
      pg="$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')"
      if [ -n "$pg" ]; then kill -TERM -- "-$pg" 2>/dev/null; else kill -TERM "$p"; fi
      sleep 10
      if kill -0 "$p" 2>/dev/null; then [ -n "$pg" ] && kill -KILL -- "-$pg" 2>/dev/null; kill -KILL "$p" 2>/dev/null; fi
      echo "stopped (process group ${pg:-$p}). Start again later with: bash unattended/start.sh"
    else
      echo "not running"
    fi
    exit 0;;
  install)
    line="@reboot sleep 240; cd '$REPO' && PY='$PY' bash unattended/start.sh ${ARGS[*]+${ARGS[*]}} >> '$REPO/$LOGS/reboot.log' 2>&1"
    ( crontab -l 2>/dev/null | grep -v "unattended/start.sh"; echo "$line" ) | crontab - \
      && echo "installed in your crontab:" && echo "  $line" \
      && echo "(remove later with: bash unattended/start.sh --remove-reboot-resume)"
    exit 0;;
  remove)
    crontab -l 2>/dev/null | grep -v "unattended/start.sh" | crontab - && echo "removed from the crontab"
    exit 0;;
esac

if [ -f "$STATE/ALL_DONE" ] && [ $FORCE -eq 0 ]; then
  echo "the pipeline finished on $(cat "$STATE/ALL_DONE"); see $STATE/STATUS.md (--force to run it again)"
  exit 0
fi
[ $FORCE -eq 1 ] && rm -f "$STATE/ALL_DONE"
if p="$(running_pid)"; then echo "already running (pid $p): bash unattended/start.sh --status"; exit 1; fi
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "the python at '$PY' has no CUDA torch -- activate the training environment first (conda activate sign-env)"
  exit 1
fi

CMD=(bash unattended/run_all.sh)
[ ${#ARGS[@]} -gt 0 ] && CMD+=("${ARGS[@]}")
INHIBIT="no (systemd-inhibit would need a password here)"
# probe WITHOUT a terminal, exactly like the detached run: never asks for a password
if command -v systemd-inhibit >/dev/null 2>&1 \
   && systemd-inhibit --what=idle:sleep --who=GR --why=test --mode=block true </dev/null >/dev/null 2>&1; then
  CMD=(systemd-inhibit --what=idle:sleep --who="GR unattended" --why="training runs" --mode=block "${CMD[@]}")
  INHIBIT="yes, while it runs"
fi
echo "=== start $(date '+%F %T'): ${CMD[*]}" >> "$LOGS/console.out"
SETSID=(); command -v setsid >/dev/null 2>&1 && SETSID=(setsid)
rm -f "$STATE/pid"
PY="$PY" nohup ${SETSID[@]+"${SETSID[@]}"} "${CMD[@]}" >> "$LOGS/console.out" 2>&1 < /dev/null &
sleep 5                                           # run_all.sh writes its own pid to $STATE/pid
if p="$(running_pid)"; then
  echo "started (pid $p, python $PY)"
  echo "  suspend blocked by the script: $INHIBIT"
  echo "  suspend: $(suspend_state)"
  echo "  status : bash unattended/start.sh --status     (or cat $STATE/STATUS.md)"
  echo "  console: tail -f $LOGS/console.out"
  echo "  stop   : bash unattended/start.sh --stop"
else
  echo "it stopped right away -- see $LOGS/console.out:"
  tail -n 20 "$LOGS/console.out"
  exit 1
fi
