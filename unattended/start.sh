#!/usr/bin/env bash
# Start / stop the unattended pipeline (unattended/run_all.sh) in the background.
#
#   conda activate sign-env
#   bash unattended/start.sh z790                      # on z790   (add --take-vine-arms if vine cannot train)
#   bash unattended/start.sh vine                      # on vine-B660
#   bash unattended/start.sh z790 --install-reboot-resume   # optional: restart by itself after a reboot
#
#   bash unattended/start.sh z790 --status             # where is it?  (= cat unattended/state/z790/STATUS.md)
#   bash unattended/start.sh z790 --stop               # stop everything it started (training included)
#   bash unattended/start.sh z790 --remove-reboot-resume
#   bash unattended/start.sh z790 --force              # start again although it finished (ALL_DONE)
#
# It survives closing the terminal and logging out (nohup + setsid), blocks suspend while it runs
# (systemd-inhibit, when allowed), and remembers the python of the active environment for restarts.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
ROLE="${1:-}"
shift || true
case "$ROLE" in
  z790|vine) ;;
  *) echo "usage: bash unattended/start.sh <z790|vine> [--take-vine-arms] [--no-v4] [--no-triage] [--stop|--status|--force|--install-reboot-resume|--remove-reboot-resume]"; exit 2;;
esac
STATE="unattended/state/$ROLE"
LOGS="unattended/logs/$ROLE"
mkdir -p "$STATE" "$LOGS"

ACTION=start; FORCE=0; ARGS=()
for a in "$@"; do
  case "$a" in
    --stop) ACTION=stop;;
    --status) ACTION=status;;
    --install-reboot-resume) ACTION=install;;
    --remove-reboot-resume) ACTION=remove;;
    --force) FORCE=1;;
    *) ARGS+=("$a");;
  esac
done

# python of the training environment: the active one (remembered for restarts from cron)
if [ -n "${CONDA_PREFIX:-}" ] || [ -n "${VIRTUAL_ENV:-}" ]; then
  PY="$(command -v python)"
  echo "PY='$PY'" > "$STATE/env.sh"
fi
if [ -z "${PY:-}" ] && [ -f "$STATE/env.sh" ]; then . "$STATE/env.sh"; fi
PY="${PY:-$(command -v python)}"

running_pid() {
  [ -f "$STATE/pid" ] || return 1
  local p; p="$(cat "$STATE/pid")"
  kill -0 "$p" 2>/dev/null && echo "$p"
}

case "$ACTION" in
  status)
    if p="$(running_pid)"; then echo "running (pid $p)"; else echo "not running"; fi
    [ -f "$STATE/STATUS.md" ] && cat "$STATE/STATUS.md"
    exit 0;;
  stop)
    if p="$(running_pid)"; then
      pg="$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')"
      if [ -n "$pg" ]; then kill -TERM -- "-$pg" 2>/dev/null; else kill -TERM "$p"; fi
      sleep 10
      if kill -0 "$p" 2>/dev/null; then [ -n "$pg" ] && kill -KILL -- "-$pg" 2>/dev/null; kill -KILL "$p" 2>/dev/null; fi
      echo "stopped (process group ${pg:-$p}). Start again later with: bash unattended/start.sh $ROLE ${ARGS[*]+${ARGS[*]}}"
    else
      echo "not running"
    fi
    exit 0;;
  install)
    line="@reboot sleep 240; cd '$REPO' && PY='$PY' bash unattended/start.sh $ROLE ${ARGS[*]+${ARGS[*]}} >> '$REPO/$LOGS/reboot.log' 2>&1"
    ( crontab -l 2>/dev/null | grep -v "unattended/start.sh $ROLE"; echo "$line" ) | crontab - \
      && echo "installed in your crontab:" && echo "  $line" \
      && echo "(remove later with: bash unattended/start.sh $ROLE --remove-reboot-resume)"
    exit 0;;
  remove)
    crontab -l 2>/dev/null | grep -v "unattended/start.sh $ROLE" | crontab - && echo "removed from the crontab"
    exit 0;;
esac

if [ -f "$STATE/ALL_DONE" ] && [ $FORCE -eq 0 ]; then
  echo "the $ROLE pipeline finished on $(cat "$STATE/ALL_DONE"); see $STATE/STATUS.md (--force to run it again)"
  exit 0
fi
[ $FORCE -eq 1 ] && rm -f "$STATE/ALL_DONE"
if p="$(running_pid)"; then echo "already running (pid $p): bash unattended/start.sh $ROLE --status"; exit 1; fi
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "the python at '$PY' has no CUDA torch -- activate the training environment first (conda activate sign-env)"
  exit 1
fi

CMD=(bash unattended/run_all.sh "$ROLE")
[ ${#ARGS[@]} -gt 0 ] && CMD+=("${ARGS[@]}")
INHIBIT="no (systemd-inhibit not allowed here) -- make sure automatic suspend is off"
if command -v systemd-inhibit >/dev/null 2>&1 \
   && systemd-inhibit --what=idle:sleep --who=GR --why=test --mode=block true >/dev/null 2>&1; then
  CMD=(systemd-inhibit --what=idle:sleep --who="GR unattended ($ROLE)" --why="training runs" --mode=block "${CMD[@]}")
  INHIBIT="yes, while it runs"
fi
echo "=== start $(date '+%F %T'): ${CMD[*]}" >> "$LOGS/console.out"
SETSID=(); command -v setsid >/dev/null 2>&1 && SETSID=(setsid)
rm -f "$STATE/pid"
PY="$PY" nohup ${SETSID[@]+"${SETSID[@]}"} "${CMD[@]}" >> "$LOGS/console.out" 2>&1 < /dev/null &
sleep 5                                           # run_all.sh writes its own pid to $STATE/pid
if p="$(running_pid)"; then
  echo "started the $ROLE pipeline (pid $p, python $PY)"
  echo "  suspend blocked: $INHIBIT"
  echo "  status : bash unattended/start.sh $ROLE --status     (or cat $STATE/STATUS.md)"
  echo "  console: tail -f $LOGS/console.out"
  echo "  stop   : bash unattended/start.sh $ROLE --stop"
else
  echo "it stopped right away -- see $LOGS/console.out:"
  tail -n 20 "$LOGS/console.out"
  exit 1
fi
