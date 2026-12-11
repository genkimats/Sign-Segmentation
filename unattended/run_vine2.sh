#!/usr/bin/env bash
# Unattended RUN 2 on vine (unattended/plan_vine2.py): the z790 queue (EF, EF256, EFBH, SH5, SH4), trained
# here because z790 cannot be reached, and the size controls (z790 runs in git, evaluated here, no training).
# run_all.sh (run 1) and run_z790.sh are not touched.
#
#   bash unattended/run_vine2.sh check     # preflight only (run before leaving)
#   bash unattended/run_vine2.sh           # the pipeline (normally: bash unattended/start.sh vine2)
#
# Resumable: finished steps leave unattended/state/vine2/<step>.done, finished runs are never retrained.
#   1. aliases NBX / EFJX / SZEFX (z790 face runs on vine's face) -> evaluate every evaluation-only group
#      -> first compare (size controls available after ~1-2 h)
#   2. train EF, EF256, EFBH, SH5, SH4 -> evaluate -> compare after each round
# Nothing here uses git.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
exec < /dev/null                                   # nothing may ever wait for keyboard input

MODE=run
for a in "$@"; do
  case "$a" in
    check) MODE=check;;
    vine2) ;;
    *) echo "usage: bash unattended/run_vine2.sh [check]"; exit 2;;
  esac
done

PY="${PY:-$(command -v python)}"
STATE="unattended/state/vine2"
LOGS="unattended/logs/vine2"
mkdir -p "$STATE" "$LOGS"
QUEUE="$STATE/queue.json"
export PYTHONUNBUFFERED=1 SELECTION_METRIC=frame_f1 MPLBACKEND=Agg TQDM_MININTERVAL=30   # small logs

if [ "$MODE" = "check" ]; then
  exec "$PY" unattended/preflight_vine2.py --e2e
fi

# one pipeline at a time
exec 9>"$STATE/run.lock"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
  echo "another run_vine2.sh is running (lock $STATE/run.lock)"; exit 1
fi
echo $$ > "$STATE/pid"                              # start.sh --status / --stop use it

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/pipeline.log"; }

queue_len() {
  "$PY" - "$QUEUE" <<'PYEOF'
import json, sys
try:
    q = json.load(open(sys.argv[1]))
except Exception:
    q = [{}]
print(max(0, len(q) - 1))
PYEOF
}

write_status() {
  {
    echo "# Unattended run 2 (z790 queue + size controls) on $(hostname)"
    echo "updated $(date '+%F %T')"
    [ -f "$STATE/ALL_DONE" ] && echo "**ALL DONE** $(cat "$STATE/ALL_DONE")"
    echo
    echo "## Steps"
    for f in "$STATE"/*.done; do [ -e "$f" ] && echo "- $(basename "$f" .done): done $(cat "$f")"; done
    if [ -s "$STATE/failed_steps.txt" ]; then echo; echo "## Failed steps"; sed 's/^/- /' "$STATE/failed_steps.txt"; fi
    echo
    "$PY" unattended/plan_vine2.py status 2>&1
    if [ -s "$QUEUE.failed.jsonl" ]; then
      echo; echo "## Failed training jobs (each run is tried twice)"
      "$PY" - "$QUEUE.failed.jsonl" <<'PYEOF'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print(f"- {r['time']} {r['run']}: {r['error'][:300]}")
PYEOF
    fi
    echo
    echo "Results: evaluation_phrase/auto_compare/vine2/compare_summary.txt"
    echo "Logs:    $LOGS/"
  } > "$STATE/STATUS.md.tmp.${BASHPID:-$$}" 2>&1 && mv "$STATE/STATUS.md.tmp.${BASHPID:-$$}" "$STATE/STATUS.md"
}

# step NAME command...   (skipped if STATE/NAME.done exists; a failure is recorded and the pipeline goes on)
# ALWAYS=1 step NAME ... runs every time and leaves no .done marker
step() {
  local name="$1"; shift
  if [ "${ALWAYS:-0}" != 1 ] && [ -f "$STATE/$name.done" ]; then log "skip  $name (done $(cat "$STATE/$name.done"))"; return 0; fi
  log "start $name"
  local t0; t0=$(date +%s)
  "$@" >> "$LOGS/$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    [ "${ALWAYS:-0}" != 1 ] && date '+%F %T' > "$STATE/$name.done"
    log "done  $name ($(( ($(date +%s) - t0) / 60 )) min)"
  else
    echo "$(date '+%F %T') $name (rc=$rc, log $LOGS/$name.log)" >> "$STATE/failed_steps.txt"
    log "FAILED $name (rc=$rc) -- see $LOGS/$name.log; continuing"
  fi
  write_status
  return $rc
}

train_queue() {
  local tries=0
  while [ "$(queue_len)" -gt 0 ] && [ $tries -lt 3 ]; do
    log "training: $(queue_len) job(s) queued (log $LOGS/train.log)"
    "$PY" train_phrase.py --queue-file "$QUEUE" --selection-metric frame_f1 --keep-going >> "$LOGS/train.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
      tries=$((tries + 1))
      log "train_phrase.py stopped with rc=$rc; restart $tries/3 in 2 min"
      sleep 120
    fi
    write_status
  done
}

evaluate_done() {
  local split p model
  for model in multistream_bilstm bilstm_2023; do
    for split in val test; do
      p="$("$PY" unattended/plan_vine2.py need-eval --split "$split" --model "$model" 2>>"$LOGS/evaluate.log")"
      if [ -n "$p" ]; then
        log "evaluating $model on $split: prefixes $p"
        "$PY" evaluate_phrase.py --model "$model" --prefixes $p --split "$split" --save-predictions \
          >> "$LOGS/evaluate.log" 2>&1 || log "evaluate_phrase.py rc=$? ($model, $split; see $LOGS/evaluate.log)"
      fi
    done
  done
  write_status
}

queue_all() {
  "$PY" unattended/plan_vine2.py queue --phase 1 >> "$LOGS/queue.log" 2>&1
}

# ---------------------------------------------------------------------------------------------------------
log "=== run_vine2.sh on $(hostname) (python $PY)"
write_status
ALWAYS=1 step preflight "$PY" unattended/preflight_vine2.py

# part 2 first (no training): the size controls, so their results exist after the first hour or two
ALWAYS=1 step aliases "$PY" unattended/plan_vine2.py make-aliases
evaluate_done
ALWAYS=1 step compare "$PY" compare_new_arms.py --plan vine2

# part 1: train the z790 queue
round=0
while :; do
  round=$((round + 1))
  queue_all
  [ "$(queue_len)" -eq 0 ] && break
  if [ $round -gt 6 ]; then log "stopping the training loop after 6 rounds"; break; fi
  train_queue
  evaluate_done
  ALWAYS=1 step compare "$PY" compare_new_arms.py --plan vine2
done
evaluate_done
ALWAYS=1 step compare "$PY" compare_new_arms.py --plan vine2
date '+%F %T' > "$STATE/ALL_DONE"
write_status
log "=== ALL DONE. Summary: $STATE/STATUS.md"
