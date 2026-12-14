#!/usr/bin/env bash
# Unattended EARLY-FUSION run on z790 (unattended/plan_z790.py; vine's run_all.sh is not touched).
#
#   bash unattended/run_z790.sh check     # preflight only (run before leaving)
#   bash unattended/run_z790.sh           # the pipeline (normally: bash unattended/start.sh z790)
#
# Resumable like run_all.sh: finished steps leave unattended/state/z790/<step>.done, finished runs are never
# retrained, the face re-extraction resumes per video. Nothing here uses git.
#
#   Current plan (2026-12-15): REPLICATION of EF and SH4 with the v3 face, against 491-493 (vine trained them
#   on its own face). GPU: train EF, SH4 -> evaluate (val + test; also the reference runs whose predictions are
#   missing) -> compare_new_arms.py --plan z790. ~12 GPU hours.
#   --with-v4: also the face re-extraction on the CPU (as on vine) -> X aliases (491-493 on that face).
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
exec < /dev/null                                   # nothing may ever wait for keyboard input

MODE=run; NO_V4=1          # replication with the v3 face: no re-extraction unless --with-v4
for a in "$@"; do
  case "$a" in
    check) MODE=check;;
    z790) ;;
    --no-v4) NO_V4=1;;
    --with-v4) NO_V4=0;;
    *) echo "usage: bash unattended/run_z790.sh [check] [--with-v4]"; exit 2;;
  esac
done

PY="${PY:-$(command -v python)}"
STATE="unattended/state/z790"
LOGS="unattended/logs/z790"
mkdir -p "$STATE" "$LOGS"
QUEUE="$STATE/queue.json"
export PYTHONUNBUFFERED=1 SELECTION_METRIC=frame_f1 MPLBACKEND=Agg TQDM_MININTERVAL=30   # small logs
NCPU="$(nproc 2>/dev/null || echo 8)"
V4_WORKERS="${V4_WORKERS:-$(( NCPU > 5 ? NCPU - 4 : 1 ))}"     # the GPU needs little CPU meanwhile
BUILD_WORKERS="${BUILD_WORKERS:-$(( NCPU / 4 > 1 ? NCPU / 4 : 1 ))}"

if [ "$MODE" = "check" ]; then
  if [ $NO_V4 -eq 0 ]; then exec "$PY" unattended/preflight_z790.py --e2e --with-v4; fi
  exec "$PY" unattended/preflight_z790.py --e2e
fi

# one pipeline at a time
exec 9>"$STATE/run.lock"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
  echo "another run_all.sh is running (lock $STATE/run.lock)"; exit 1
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
    echo "# Unattended early-fusion pipeline on $(hostname)"
    echo "updated $(date '+%F %T')"
    [ -f "$STATE/ALL_DONE" ] && echo "**ALL DONE** $(cat "$STATE/ALL_DONE")"
    echo
    echo "## Steps"
    for f in "$STATE"/*.done; do [ -e "$f" ] && echo "- $(basename "$f" .done): done $(cat "$f")"; done
    if [ -s "$STATE/failed_steps.txt" ]; then echo; echo "## Failed steps"; sed 's/^/- /' "$STATE/failed_steps.txt"; fi
    echo
    "$PY" unattended/plan_z790.py status 2>&1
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
    echo "Results: evaluation_phrase/auto_compare/z790/compare_summary.txt"
    echo "Face re-extraction: processed_data/face_v4/_report.json, processed_data/cues_head_v4/_report.json"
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
      p="$("$PY" unattended/plan_z790.py need-eval --split "$split" --model "$model" 2>>"$LOGS/evaluate.log")"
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
  "$PY" unattended/plan_z790.py queue --phase 1 >> "$LOGS/queue.log" 2>&1
}

face_pipeline() {    # background: re-extraction -> new folders -> queue phase 1 (the trainer picks it up)
  step v4_extract "$PY" data_processing/extract_face_v4.py --workers "$V4_WORKERS" || return 1
  step v4_streams "$PY" data_processing/make_v4_streams.py --workers "$BUILD_WORKERS" || return 1
  step head_v0 "$PY" data_processing/make_head_stream_v0.py --from-v4 processed_data/face_v4 --workers "$BUILD_WORKERS"
  step neutral_face "$PY" data_processing/make_neutral_face.py --in-dir processed_data/face_keypoints_normalized_v4 \
       --out-dir processed_data/face_keypoints_neutral_v4 --workers "$BUILD_WORKERS"
  "$PY" unattended/plan_z790.py make-aliases >> "$LOGS/queue.log" 2>&1
  log "face folders ready; X aliases made"
}


# ---------------------------------------------------------------------------------------------------------
log "=== run_z790.sh on $(hostname) (python $PY, $NCPU CPU threads, $V4_WORKERS extraction workers)"
write_status
if [ $NO_V4 -eq 0 ]; then V4FLAG=--with-v4; else V4FLAG=; fi
ALWAYS=1 step preflight "$PY" unattended/preflight_z790.py --no-extract-test $V4FLAG

FACE_PID=""
if [ $NO_V4 -eq 0 ] && { [ ! -f "$STATE/v4_streams.done" ] || [ ! -f "$STATE/head_v0.done" ] || [ ! -f "$STATE/neutral_face.done" ]; }; then
  if [ -f "$STATE/v4_extract.done" ] || "$PY" data_processing/extract_face_v4.py --check --workers 1 >> "$LOGS/v4_check.log" 2>&1; then
    face_pipeline >> "$LOGS/face_pipeline.log" 2>&1 &
    FACE_PID=$!
    log "face pipeline started in the background (pid $FACE_PID)"
  else
    echo "$(date '+%F %T') v4_check (log $LOGS/v4_check.log): no face re-extraction (EF arms are not affected)" >> "$STATE/failed_steps.txt"
    log "face re-extraction check FAILED -- see $LOGS/v4_check.log; the early-fusion arms train anyway"
  fi
elif [ $NO_V4 -eq 0 ]; then
  "$PY" unattended/plan_z790.py make-aliases >> "$LOGS/queue.log" 2>&1
fi

round=0
while :; do
  round=$((round + 1))
  queue_all
  [ "$(queue_len)" -eq 0 ] && break
  if [ $round -gt 6 ]; then log "stopping the training loop after 6 rounds"; break; fi
  train_queue
  evaluate_done
done
evaluate_done
ALWAYS=1 step compare "$PY" compare_new_arms.py --plan z790
if [ -n "$FACE_PID" ] && kill -0 "$FACE_PID" 2>/dev/null; then
  log "training done; waiting for the face pipeline (pid $FACE_PID)"
  wait "$FACE_PID"
fi
[ $NO_V4 -eq 0 ] && "$PY" unattended/plan_z790.py make-aliases >> "$LOGS/queue.log" 2>&1
evaluate_done
ALWAYS=1 step compare "$PY" compare_new_arms.py --plan z790
date '+%F %T' > "$STATE/ALL_DONE"
write_status
log "=== ALL DONE. Summary: $STATE/STATUS.md"
