# Unattended runs: feature-specific encoder ideas (A, B, C, D, E) + triage + signal check

Everything runs without input once started, survives logout, resumes after a reboot (optional), and never uses git.
Plan and reasons: `claude/encoder_ideas.md` (project doc). Run names and arms: `unattended/plan.py`.

## What each machine does

| machine | role | work | GPU time |
|---|---|---|---|
| z790 | `z790` | v4 face re-extraction (CPU, background) → head stream v0 → train **A0** → once v4 is ready train **A1, B, C1, C2** → evaluate (val + test) → compare with 491–493 → signal check | 15 runs, ~30 h |
| vine-B660 | `vine` | triage of the old arms (validation only, 1244581_B left out) → neutral face → train **R** (same-machine reference), **D1, D2, E** → evaluate → compare | 12 runs, ~24 h |

| arm | change against the proposed model (B+H+Fc, v3 face, 3 seeds) | runs |
|---|---|---|
| A0 | + head stream v0 (from the v3 crop files) | z790 600–602 |
| A1 | + head stream from the rigid fit (v4) | z790 603–605 |
| B | frontalized face points (v4) + head stream | z790 606–608 |
| C1 | B+H + separate head and blendshape encoders (no face points) | z790 609–611 |
| C2 | proposed + separate head and blendshape encoders | z790 612–614 |
| D1 | face per articulator, multi-rate | vine 703–705 (z790 615–617 with `--take-vine-arms`) |
| D2 | face per articulator, all 0.34 s (control for D1) | vine 706–708 (z790 618–620) |
| E | neutral-face-subtracted face points | vine 709–711 (z790 621–623) |
| R | nothing: the proposed recipe retrained on vine | vine 700–702 |

All runs: `multistream_bilstm`, best epoch by validation Frame F1 (forced in each config), window 512.

## Before leaving (both machines)

1. Bring both repos up to date the way you normally do (the reference checkpoints 491–493 and the old triage
   checkpoints are in the repo), then apply the patch:
   ```bash
   cd ~/GR/Sign-Segmentation
   git apply --check unattended.patch && git apply unattended.patch
   conda activate sign-env
   ```
2. Check (2–5 min; also builds every arm's model once and evaluates run 491 on validation):
   ```bash
   bash unattended/run_all.sh check z790     # on z790
   bash unattended/run_all.sh check vine     # on vine-B660
   ```
   It ends with **READY** or **NOT READY** and a list of what to fix.
3. If vine is NOT READY because data is missing (likely the v3 face, and HaMeR / kinematic files of the 31
   re-included videos), copy exactly the missing files from z790 (run on vine):
   ```bash
   rsync -av --files-from=unattended/state/vine/missing_files.txt <user>@z790:~/GR/Sign-Segmentation/ ./
   ```
   (or the same with a USB drive as the source), then run the check again.
   If you cannot copy: start z790 with `--take-vine-arms` (it then trains D1, D2, E too) and vine only does
   the triage (it still starts its training part, which simply skips arms without data).
4. Power: turn **automatic suspend off** (Settings → Power). `start.sh` also blocks suspend while it runs when
   the system allows it (it tells you).
5. Start:
   ```bash
   bash unattended/start.sh z790              # or: bash unattended/start.sh z790 --take-vine-arms
   bash unattended/start.sh vine
   ```
   Optional, recommended: restart by itself after a reboot (crontab `@reboot`; remove it when you are back):
   ```bash
   bash unattended/start.sh z790 --install-reboot-resume
   ```

## While away / when back

```bash
bash unattended/start.sh z790 --status        # = cat unattended/state/z790/STATUS.md
tail -f unattended/logs/z790/pipeline.log
bash unattended/start.sh z790 --stop          # stops everything it started, training included
bash unattended/start.sh z790 --remove-reboot-resume
```

Results (each machine writes its own):

| file | what |
|---|---|
| `unattended/state/<role>/STATUS.md` | every run: done / failed, predictions present; failed steps and jobs |
| `evaluation_phrase/auto_compare/<role>/compare_summary.txt` | arms vs reference: test boundary F1 (peak + threshold tuned on val), Frame F1, P / R, short-pause recall, differences with 95% CIs |
| `evaluation_phrase/triage/triage_summary.txt` (vine) | old arms, validation only: tuned and leave-one-video-out boundary F1 vs the pooled references |
| `evaluation_phrase/signal_check/signal_summary.txt` (z790) | head movement / blinks at phrase starts vs within-phrase pauses (train) and at missed vs found starts (test) |
| `processed_data/cues_head_v4/_report.json` | rigid-fit quality per video, agreement with MediaPipe's own head pose |

To compare vine's arms with z790's on one machine, copy vine's `evaluation_phrase/predictions/multistream_bilstm-70*`
folders to z790 and run e.g.
`python compare_new_arms.py --groups "REF=multistream_bilstm-491,multistream_bilstm-492,multistream_bilstm-493" "D1=multistream_bilstm-703,multistream_bilstm-704,multistream_bilstm-705"`.

## How it stays safe without you

- `train_phrase.py --keep-going`: a job that raises is logged (`unattended/state/<role>/queue.json.failed.jsonl`)
  and the queue goes on; each run is tried at most twice. If the trainer itself dies, it is restarted (3 times).
- Fixed run names (600–623, 700–714): a restart never retrains a finished run and never touches a run it did not
  make (manual runs end at 496). The queue file is separate from your `train_queue_phrase.json`.
- Finished steps leave `unattended/state/<role>/<step>.done`; the v4 extraction resumes per video.
- The extraction workers raise their own OOM-kill priority and wait when RAM runs low, so the trainer is the last
  thing the kernel would kill; a crashed worker pool restarts with one worker fewer.
- New feature folders are written next to the old ones (`cues_head_v0`, `face_keypoints_neutral_v3`, `face_v4`,
  `cues_head_v4`, `cues_head_blend_v4`, `face_keypoints_frontal_v4`); v3 is only read.
- Nothing waits for keyboard input (stdin is `/dev/null`; the trainer uses Frame F1 when there is no terminal).

## Files

| file | purpose |
|---|---|
| `unattended/run_all.sh` | the pipeline (`check` mode = preflight) |
| `unattended/start.sh` | background start / status / stop / reboot resume |
| `unattended/plan.py` | arms, machines, run names, idempotent queue builder, status |
| `unattended/preflight.py` | checks environment, code, data, runs; builds every arm's model |
| `data_processing/make_head_stream_v0.py` | head stream v0 from the v3 crop files (A0) |
| `data_processing/make_neutral_face.py` | v3 face minus each video's median face (E) |
| `data_processing/extract_face_v4.py` | head-crop re-extraction with blendshapes, matrices, anchors, irises |
| `data_processing/make_v4_streams.py` | rigid fit → head stream, frontalized face, head + blendshape cue file (A1, B, C) |
| `data_processing/stream_build_utils.py` | shared helpers of the four scripts above |
| `triage_old_arms.py`, `compare_new_arms.py`, `signal_check.py` | analyses |
| `train_phrase.py` (patched) | `--selection-metric`, `--queue-file`, `--keep-going`, locked queue writes |
| `src/models.py`, `src/model_factory.py` (patched) | `cue_groups`: separate encoders inside the cue stream (C1, C2) |
