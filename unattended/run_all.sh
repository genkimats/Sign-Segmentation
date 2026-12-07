#!/usr/bin/env bash
# Unattended pipeline for the feature-specific encoder study (unattended/README.md).
#
#   bash unattended/run_all.sh check z790            # preflight only (run on each machine before leaving)
#   bash unattended/run_all.sh check vine
#   bash unattended/run_all.sh z790 [--take-vine-arms] [--no-v4]
#   bash unattended/run_all.sh vine [--no-triage]
#
# Normally started with unattended/start.sh (background, survives logout, blocks suspend).
# Resumable: finished steps leave unattended/state/<role>/<step>.done, finished runs are never retrained,
# so starting it again (by hand or after a reboot) continues where it stopped. Nothing here uses git.
#
# z790 : v4 re-extraction in the background (CPU) | head stream v0 | train A0 (+ D1 D2 E with
#        --take-vine-arms) | then A1 B C1 C2 once the v4 streams exist | evaluate | compare | signal check
# vine : triage of the old arms (validation only) | neutral face | train R D1 D2 E | evaluate | compare
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 2
exec < /dev/null                                   # nothing may ever wait for keyboard input

MODE="${1:-}"
shift || true
if [ "$MODE" = "check" ]; then ROLE="${1:-}"; shift || true; else ROLE="$MODE"; fi
case "$ROLE" in
  z790|vine) ;;
  *) echo "usage: bash unattended/run_all.sh [check] <z790|vine> [--take-vine-arms] [--no-v4] [--no-triage]"; exit 2;;
esac
TAKE=""; NO_V4=0; NO_TRIAGE=0
for a in "$@"; do
  case "$a" in
    --take-vine-arms) TAKE="--take-vine-arms";;
    --no-v4) NO_V4=1;;
    --no-triage) NO_TRIAGE=1;;
    *) echo "unknown option: $a"; exit 2;;
  esac
done

PY="${PY:-$(command -v python)}"
STATE="unattended/state/$ROLE"
LOGS="unattended/logs/$ROLE"
mkdir -p "$STATE" "$LOGS"
QUEUE="$STATE/queue.json"
export PYTHONUNBUFFERED=1 SELECTION_METRIC=frame_f1 MPLBACKEND=Agg TQDM_MININTERVAL=30   # small logs
NCPU="$(nproc 2>/dev/null || echo 8)"
V4_WORKERS="${V4_WORKERS:-$(( NCPU / 2 > 2 ? NCPU / 2 - 1 : 1 ))}"
BUILD_WORKERS="${BUILD_WORKERS:-$(( NCPU / 4 > 1 ? NCPU / 4 : 1 ))}"

if [ "$MODE" = "check" ]; then
  exec "$PY" unattended/preflight.py --role "$ROLE" $TAKE --e2e
fi

# one pipeline per role at a time
exec 9>"$STATE/run.lock"
if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
  echo "another run_all.sh for $ROLE is running (lock $STATE/run.lock)"; exit 1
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
    echo "# Unattended pipeline: $ROLE on $(hostname)"
    echo "updated $(date '+%F %T')"
    [ -f "$STATE/ALL_DONE" ] && echo "**ALL DONE** $(cat "$STATE/ALL_DONE")"
    echo
    echo "## Steps"
    for f in "$STATE"/*.done; do [ -e "$f" ] && echo "- $(basename "$f" .done): done $(cat "$f")"; done
    if [ -s "$STATE/failed_steps.txt" ]; then echo; echo "## Failed steps"; sed 's/^/- /' "$STATE/failed_steps.txt"; fi
    echo
    "$PY" unattended/plan.py status --role "$ROLE" $TAKE 2>&1
    if [ -s "$QUEUE.failed.jsonl" ]; then
      echo; echo "## Failed training jobs (also retried once)"
      "$PY" - "$QUEUE.failed.jsonl" <<'PYEOF'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print(f"- {r['time']} {r['run']}: {r['error'][:300]}")
PYEOF
    fi
    echo
    echo "Results: evaluation_phrase/auto_compare/$ROLE/compare_summary.txt"
    [ "$ROLE" = vine ] && echo "Triage:  evaluation_phrase/triage/triage_summary.txt"
    [ "$ROLE" = z790 ] && echo "Signal check: evaluation_phrase/signal_check/signal_summary.txt"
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
    p="$("$PY" unattended/plan.py need-eval --role "$ROLE" --split "$split" --with-reference $TAKE 2>>"$LOGS/evaluate.log")"
    if [ -n "$p" ]; then
      log "evaluating on $split: prefixes $p"
      "$PY" evaluate_phrase.py --model multistream_bilstm --prefixes $p --split "$split" --save-predictions \
        >> "$LOGS/evaluate.log" 2>&1 || log "evaluate_phrase.py rc=$? on $split (see $LOGS/evaluate.log)"
    fi
  done
  write_status
}

queue_all() {
  "$PY" unattended/plan.py queue --role "$ROLE" --phase 1 $TAKE >> "$LOGS/queue.log" 2>&1
  if [ "$ROLE" = z790 ]; then
    "$PY" unattended/plan.py queue --role "$ROLE" --phase 2 $TAKE >> "$LOGS/queue.log" 2>&1
  fi
}

v4_pipeline() {      # background on z790: extraction -> streams -> queue phase 2 (the trainer picks it up)
  step v4_extract "$PY" data_processing/extract_face_v4.py --workers "$V4_WORKERS" || return 1
  step v4_streams "$PY" data_processing/make_v4_streams.py --workers "$BUILD_WORKERS" || return 1
  "$PY" unattended/plan.py queue --role "$ROLE" --phase 2 $TAKE >> "$LOGS/queue.log" 2>&1
  log "v4 streams ready; phase-2 runs queued"
}

ARMS=" $("$PY" - "$ROLE" "$TAKE" <<'PYEOF'
import sys
sys.path.insert(0, "unattended")
import plan
print(" ".join(plan.role_arms(sys.argv[1], None, sys.argv[2] == "--take-vine-arms")))
PYEOF
) "
needs_arm() { case "$ARMS" in *" $1 "*) return 0;; *) return 1;; esac; }

# ---------------------------------------------------------------------------------------------------------
log "=== run_all.sh $ROLE $TAKE (python $PY, host $(hostname)); arms:$ARMS"
write_status
ALWAYS=1 step preflight "$PY" unattended/preflight.py --role "$ROLE" $TAKE

V4_PID=""
if [ "$ROLE" = z790 ] && [ $NO_V4 -eq 0 ] && [ ! -f "$STATE/v4_streams.done" ]; then
  if "$PY" data_processing/extract_face_v4.py --check >> "$LOGS/v4_check.log" 2>&1; then
    v4_pipeline >> "$LOGS/v4_pipeline.log" 2>&1 &
    V4_PID=$!
    log "v4 pipeline started in the background (pid $V4_PID, $V4_WORKERS extraction workers)"
  else
    echo "$(date '+%F %T') v4_check (log $LOGS/v4_check.log): arms A1 B C1 C2 cannot run" >> "$STATE/failed_steps.txt"
    log "v4 check FAILED -- see $LOGS/v4_check.log; phase 2 (A1 B C1 C2) will not run"
  fi
fi

if [ "$ROLE" = vine ] && [ $NO_TRIAGE -eq 0 ]; then
  TRIAGE_PREFIXES="$("$PY" -c "import triage_old_arms as T; print(' '.join(str(p) for _, ps, _ in T.REFERENCES + T.ARMS for p in ps))")"
  step triage_eval "$PY" evaluate_phrase.py --model multistream_bilstm --prefixes $TRIAGE_PREFIXES --split val --save-predictions
  step triage "$PY" triage_old_arms.py
fi

if needs_arm A0; then step head_v0 "$PY" data_processing/make_head_stream_v0.py --workers "$BUILD_WORKERS"; fi
if needs_arm E; then step neutral_face "$PY" data_processing/make_neutral_face.py --workers "$BUILD_WORKERS"; fi

round=0
while :; do
  round=$((round + 1))
  queue_all
  if [ "$(queue_len)" -eq 0 ]; then
    if [ -n "$V4_PID" ] && kill -0 "$V4_PID" 2>/dev/null; then
      log "queue empty; waiting for the v4 pipeline (pid $V4_PID)"
      wait "$V4_PID"
      V4_PID=""
      continue
    fi
    break
  fi
  if [ $round -gt 10 ]; then log "stopping the training loop after 10 rounds"; break; fi
  train_queue
  evaluate_done
done
[ -n "$V4_PID" ] && wait "$V4_PID"
evaluate_done

ALWAYS=1 step compare "$PY" compare_new_arms.py --role "$ROLE" $TAKE
if [ "$ROLE" = z790 ] && [ -f "$STATE/v4_streams.done" ]; then
  ALWAYS=1 step signal_check "$PY" signal_check.py
fi
date '+%F %T' > "$STATE/ALL_DONE"
write_status
log "=== ALL DONE ($ROLE). Summary: $STATE/STATUS.md"
