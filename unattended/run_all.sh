#!/usr/bin/env bash
# Unattended pipeline for the feature-specific encoder study, all on vine-B660 (unattended/README.md).
#
#   bash unattended/run_all.sh check          # preflight only (run before leaving)
#   bash unattended/run_all.sh [--no-triage]  # the pipeline (normally through unattended/start.sh)
#
# Resumable: finished steps leave unattended/state/vine/<step>.done, finished runs are never retrained, the
# face re-extraction resumes per video; starting it again (by hand or after a reboot) continues where it
# stopped. Nothing here uses git.
#
#   background (CPU): face re-extraction -> new face folders + head / blendshape streams -> head v0 ->
#                     neutral face -> X aliases (491-493 on this face) -> queue phase 1
#   foreground (GPU): triage of the old arms (validation only) -> train BH while the face is extracted ->
#                     train R A1 B C2 E D1 D2 C1 A0 -> evaluate (val + test) -> compare -> signal check
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
exec < /dev/null                                   # nothing may ever wait for keyboard input

MODE=run; NO_TRIAGE=0
for a in "$@"; do
  case "$a" in
    check) MODE=check;;
    vine) ;;                                      # accepted for compatibility with the earlier version
    --no-triage) NO_TRIAGE=1;;
    *) echo "usage: bash unattended/run_all.sh [check] [--no-triage]"; exit 2;;
  esac
done

PY="${PY:-$(command -v python)}"
STATE="unattended/state/vine"
LOGS="unattended/logs/vine"
mkdir -p "$STATE" "$LOGS"
QUEUE="$STATE/queue.json"
export PYTHONUNBUFFERED=1 SELECTION_METRIC=frame_f1 MPLBACKEND=Agg TQDM_MININTERVAL=30   # small logs
NCPU="$(nproc 2>/dev/null || echo 8)"
V4_WORKERS="${V4_WORKERS:-$(( NCPU > 5 ? NCPU - 4 : 1 ))}"     # the GPU needs little CPU meanwhile
BUILD_WORKERS="${BUILD_WORKERS:-$(( NCPU / 4 > 1 ? NCPU / 4 : 1 ))}"

if [ "$MODE" = "check" ]; then
  exec "$PY" unattended/preflight.py --e2e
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
    echo "# Unattended pipeline on $(hostname)"
    echo "updated $(date '+%F %T')"
    [ -f "$STATE/ALL_DONE" ] && echo "**ALL DONE** $(cat "$STATE/ALL_DONE")"
    echo
    echo "## Steps"
    for f in "$STATE"/*.done; do [ -e "$f" ] && echo "- $(basename "$f" .done): done $(cat "$f")"; done
    if [ -s "$STATE/failed_steps.txt" ]; then echo; echo "## Failed steps"; sed 's/^/- /' "$STATE/failed_steps.txt"; fi
    echo
    "$PY" unattended/plan.py status 2>&1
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
    echo "Results: evaluation_phrase/auto_compare/vine/compare_summary.txt"
    echo "Triage:  evaluation_phrase/triage/triage_summary.txt"
    echo "Signal check: evaluation_phrase/signal_check/signal_summary.txt"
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
  local split p
  for split in val test; do
    p="$("$PY" unattended/plan.py need-eval --split "$split" 2>>"$LOGS/evaluate.log")"
    if [ -n "$p" ]; then
      log "evaluating on $split: prefixes $p"
      "$PY" evaluate_phrase.py --model multistream_bilstm --prefixes $p --split "$split" --save-predictions \
        >> "$LOGS/evaluate.log" 2>&1 || log "evaluate_phrase.py rc=$? on $split (see $LOGS/evaluate.log)"
    fi
  done
  write_status
}

queue_all() {
  "$PY" unattended/plan.py queue --phase 0 >> "$LOGS/queue.log" 2>&1
  "$PY" unattended/plan.py queue --phase 1 >> "$LOGS/queue.log" 2>&1
}

face_pipeline() {    # background: re-extraction -> new folders -> queue phase 1 (the trainer picks it up)
  step v4_extract "$PY" data_processing/extract_face_v4.py --workers "$V4_WORKERS" || return 1
  step v4_streams "$PY" data_processing/make_v4_streams.py --workers "$BUILD_WORKERS" || return 1
  step head_v0 "$PY" data_processing/make_head_stream_v0.py --from-v4 processed_data/face_v4 --workers "$BUILD_WORKERS"
  step neutral_face "$PY" data_processing/make_neutral_face.py --in-dir processed_data/face_keypoints_normalized_v4 \
       --out-dir processed_data/face_keypoints_neutral_v4 --workers "$BUILD_WORKERS"
  "$PY" unattended/plan.py make-aliases >> "$LOGS/queue.log" 2>&1
  "$PY" unattended/plan.py queue --phase 1 >> "$LOGS/queue.log" 2>&1
  log "face folders ready; phase-1 runs queued"
}

reference_runs() {   # for the signal check: R if it is finished, else X
  "$PY" - <<'PYEOF'
import sys
sys.path.insert(0, "unattended")
import plan
for code in ("R", plan.ALIAS_CODE):
    runs = plan.run_names(code)
    if all(plan.run_done(r) and plan.has_predictions(r, "test") and plan.has_predictions(r, "val") for r in runs):
        print(" ".join(runs))
        break
PYEOF
}

# ---------------------------------------------------------------------------------------------------------
log "=== run_all.sh on $(hostname) (python $PY, $NCPU CPU threads, $V4_WORKERS extraction workers)"
write_status
ALWAYS=1 step preflight "$PY" unattended/preflight.py --no-extract-test

FACE_PID=""
if [ ! -f "$STATE/v4_streams.done" ] || [ ! -f "$STATE/head_v0.done" ] || [ ! -f "$STATE/neutral_face.done" ]; then
  if [ -f "$STATE/v4_extract.done" ] || "$PY" data_processing/extract_face_v4.py --check --workers 1 >> "$LOGS/v4_check.log" 2>&1; then
    face_pipeline >> "$LOGS/face_pipeline.log" 2>&1 &
    FACE_PID=$!
    log "face pipeline started in the background (pid $FACE_PID)"
  else
    echo "$(date '+%F %T') v4_check (log $LOGS/v4_check.log): no face re-extraction -> only BH can train" >> "$STATE/failed_steps.txt"
    log "face re-extraction check FAILED -- see $LOGS/v4_check.log; only the arms without a face (BH) can train"
  fi
else
  "$PY" unattended/plan.py make-aliases >> "$LOGS/queue.log" 2>&1
fi

if [ $NO_TRIAGE -eq 0 ]; then
  TRIAGE_PREFIXES="$("$PY" -c "import triage_old_arms as T; print(' '.join(str(p) for _, ps, _ in T.REFERENCES + T.ARMS for p in ps))")"
  step triage_eval "$PY" evaluate_phrase.py --model multistream_bilstm --prefixes $TRIAGE_PREFIXES --split val --save-predictions
  step triage "$PY" triage_old_arms.py
fi

round=0
while :; do
  round=$((round + 1))
  queue_all
  if [ "$(queue_len)" -eq 0 ]; then
    if [ -n "$FACE_PID" ] && kill -0 "$FACE_PID" 2>/dev/null; then
      log "queue empty; waiting for the face pipeline (pid $FACE_PID)"
      wait "$FACE_PID"
      FACE_PID=""
      continue
    fi
    break
  fi
  if [ $round -gt 12 ]; then log "stopping the training loop after 12 rounds"; break; fi
  train_queue
  evaluate_done
done
[ -n "$FACE_PID" ] && wait "$FACE_PID"
evaluate_done

ALWAYS=1 step compare "$PY" compare_new_arms.py
REFS="$(reference_runs)"
if [ -f "$STATE/v4_streams.done" ] && [ -n "$REFS" ]; then
  ALWAYS=1 step signal_check "$PY" signal_check.py --runs $REFS
fi
date '+%F %T' > "$STATE/ALL_DONE"
write_status
log "=== ALL DONE. Summary: $STATE/STATUS.md"
