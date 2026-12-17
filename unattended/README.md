# Unattended runs on vine-B660: feature-specific encoder ideas (A, B, C, D, E) + triage + signal check

Everything runs on **vine-B660** (z790 is not used), without input once started, survives logout, resumes after a
reboot (optional), and never uses git. Plan and reasons: `claude/encoder_ideas.md`. Run names and arms:
`unattended/plan.py`.

## Why it looks different from the z790 plan

vine has no v3 face (the head-crop face was extracted on z790). So the face is **re-extracted on vine** with the
same head-crop procedure (`extract_face_v4.py`), which also saves blendshapes, transformation matrices, rigid
anchor points and irises. From that one pass come:

- `face_keypoints_normalized_v4`: the v3 face of this machine (same procedure; on synthetic data it equals the v3
  normalization of the same points within 0.0004 inter-ocular distances);
- the frontalized face, the head streams (v0 and rigid fit), the blendshape cue file and the neutral face.

All arms are therefore compared with **R**: the proposed model trained on vine on this face. Two more groups:

- **BH** (B+H, no face): trains while the face is extracted; R − BH = the face effect on this machine.
- **X** = the z790 checkpoints 491–493 evaluated on vine's face (no training). Compare X's test numbers with the
  z790 numbers of 491–493 to see whether the re-extraction matches v3.

## What runs

| order | arm | change against the proposed model (B+H+Fc, 3 seeds) | runs |
|---|---|---|---|
| during the extraction | BH | no face stream | 727–729 |
| 1 | R | nothing: the reference | 700–702 |
| 2 | A1 | + head stream from the rigid fit | 715–717 |
| 3 | B | frontalized face points + head stream | 718–720 |
| 4 | C2 | + separate head and blendshape encoders | 724–726 |
| 5 | E | neutral-face-subtracted face points | 709–711 |
| 6 | D1 | face per articulator, multi-rate | 703–705 |
| 7 | D2 | face per articulator, all 0.34 s (control for D1) | 706–708 |
| 8 | C1 | B+H + separate head and blendshape encoders (no face points) | 721–723 |
| 9 | A0 | + head stream v0 (eye-line pose) | 712–714 |
| eval only | X | 491–493 weights on vine's face | 791–793 |

Before training: triage of the old arms (validation only, 1244581_B left out). After: evaluation (val + test),
comparison, signal check.

Time: 30 runs × ~2 h ≈ 60 GPU hours, plus the face re-extraction on the CPU (roughly as long as the v3 head-crop
extraction took; BH and the triage use the GPU meanwhile; `unattended/logs/vine/v4_extract.log` shows a running
estimate). Expect about 3–4 days. The arms train in the order above, so an early return still finds the most
important ones finished.

## Before leaving

1. Update the repo the way you normally do (the checkpoints of 491–493 and of the old triage runs are in it), then
   apply the patch:
   ```bash
   cd ~/GR/Sign-Segmentation
   git apply --check unattended_vine.patch && git apply unattended_vine.patch
   conda activate sign-env
   ```
   If you already applied the earlier `unattended.patch`, apply `unattended_v1_to_vine.patch` instead (and stop a
   running pipeline first: `bash unattended/start.sh --stop`).
2. Check (a few minutes: test extraction of 150 frames, builds every arm's model once, evaluates run 488):
   ```bash
   bash unattended/run_all.sh check
   ```
   It ends with **READY** or **NOT READY** and what to fix. The things vine may lack:
   - `face_landmarker.task` in the repo root (the MediaPipe face landmarker; the one used for the earlier face
     extractions);
   - `mediapipe` in sign-env;
   - raw videos in `raw_data/videos/`;
   - HaMeR / kinematic files of the 31 re-included videos (the loader then skips those videos for every arm, R
     included: the arms stay comparable with each other, not with the z790 runs).
3. Power: disable suspend once (undo when back with `unmask`):
   ```bash
   sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
   ```
   (`start.sh` blocks suspend by itself only where that needs no password; it never asks.)
4. Start (and, recommended, restart by itself after a reboot):
   ```bash
   bash unattended/start.sh
   bash unattended/start.sh --install-reboot-resume
   ```

## While away / when back

```bash
bash unattended/start.sh --status        # = cat unattended/state/vine/STATUS.md
tail -f unattended/logs/vine/pipeline.log
bash unattended/start.sh --stop          # stops everything it started, training included
bash unattended/start.sh --remove-reboot-resume
```

| file | what |
|---|---|
| `unattended/state/vine/STATUS.md` | every run: done / failed, predictions present; failed steps and jobs |
| `evaluation_phrase/auto_compare/vine/compare_summary.txt` | arms vs R: test boundary F1 (peak + threshold tuned on val), Frame F1, P / R, short-pause recall, differences with 95% CIs; R − BH; X − R |
| `evaluation_phrase/triage/triage_summary.txt` | old arms, validation only: tuned and leave-one-video-out boundary F1 vs the pooled references |
| `evaluation_phrase/signal_check/signal_summary.txt` | head movement / blinks at phrase starts vs within-phrase pauses (train) and at missed vs found starts of R (test) |
| `processed_data/face_v4/_report.json`, `processed_data/cues_head_v4/_report.json` | detection share per video; rigid-fit quality and agreement with MediaPipe's own head pose |

## How it stays safe without you

- `train_phrase.py --keep-going`: a job that raises is logged (`unattended/state/vine/queue.json.failed.jsonl`) and
  the queue goes on; each run is tried at most twice. If the trainer itself dies, it is restarted (3 times).
- Fixed run names (700–729, 791–793): a restart never retrains a finished run and never touches a run it did not
  make (manual runs end at 496). The queue file is separate from your `train_queue_phrase.json`.
- An arm only starts when its data folder covers at least 98% of the split's videos.
- Finished steps leave `unattended/state/vine/<step>.done`; the extraction resumes per video.
- The extraction workers raise their own OOM-kill priority and wait when RAM runs low, so the trainer is the last
  thing the kernel would kill; a crashed worker pool restarts with one worker fewer.
- New folders only (`face_v4`, `face_keypoints_normalized_v4`, `face_keypoints_frontal_v4`, `face_keypoints_neutral_v4`,
  `cues_head_v0`, `cues_head_v4`, `cues_head_blend_v4`); nothing existing is overwritten.
- Nothing waits for keyboard input (stdin is `/dev/null`; the trainer uses Frame F1 when there is no terminal).

## Files

| file | purpose |
|---|---|
| `unattended/run_all.sh` | the pipeline (`check` = preflight) |
| `unattended/start.sh` | background start / status / stop / reboot resume |
| `unattended/plan.py` | arms, run names, X aliases, idempotent queue builder, status |
| `unattended/preflight.py` | checks environment, code, data, runs; test extraction; builds every arm's model |
| `data_processing/extract_face_v4.py` | head-crop face extraction with blendshapes, matrices, anchors, irises |
| `data_processing/make_v4_streams.py` | rigid fit → head stream, frontalized face, normalized face, head + blendshape cue file |
| `data_processing/make_head_stream_v0.py` | head stream v0 (`--from-v4`) |
| `data_processing/make_neutral_face.py` | face minus each video's median face |
| `data_processing/stream_build_utils.py` | shared helpers |
| `triage_old_arms.py`, `compare_new_arms.py`, `signal_check.py` | analyses |
| `train_phrase.py` (patched) | `--selection-metric`, `--queue-file`, `--keep-going`, locked queue writes |
| `src/models.py`, `src/model_factory.py` (patched) | `cue_groups`: separate encoders inside the cue stream (C1, C2) |

---

# z790: early-fusion run (`unattended/plan_z790.py`, `unattended/run_z790.sh`)

The new early-fusion arm is the proposed model with ONE change: every modality is fused at the input. The keypoints
(body + hands + face) go through ONE ST-GCN on the joint graph (shared weights). Its output and the raw HaMeR vector
go through ONE shared MLP branch. The fusion projection, BiLSTM (4 x 256 per direction), head and recipe are the
proposed model's (`early_fusion=True` in `src/models.py`). The Moryossef et al. (2023) re-implementation is kept as
it is.

| arm | change against 491-493 (B+H+Fc, v3 face, 3 seeds) | runs |
|---|---|---|
| EF | early fusion, shared branch 768 wide (= the three branch widths) | 800-802 |
| EF256 | early fusion, shared branch 256 wide (about the proposed model's size) | 803-805 |
| EFBH | early fusion without the face (partner of MS B+H 488-490) | 806-808 |
| SH5 | + sign head + cascade with soft pause features, detached (old 359; best in the triage) | 809-811 |
| SH4 | + sign head + cascade with soft pause features (old 358) | 812-814 |
| X | 491-493 evaluated on the face re-extracted on z790 (no training) | 891-893 |

SH5 and SH4 train after the three early-fusion arms (queue order EF, EF256, EFBH, SH5, SH4): 15 runs, ~30 GPU hours.

The face re-extraction (as on vine) runs on the CPU at the same time. Missing predictions of the reference runs
(491-496, bilstm_2023 346-357) are made by the pipeline. Results: `evaluation_phrase/auto_compare/z790/compare_summary.txt`.

```bash
git pull                                    # z790 gets the unattended/ folder and the v4 scripts
git apply --check unattended_z790.patch && git apply unattended_z790.patch
conda activate sign-env
bash unattended/run_z790.sh check           # READY?
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
bash unattended/start.sh z790
bash unattended/start.sh z790 --install-autorestart
bash unattended/start.sh z790 --status      # later
```

## Run 2 on vine-B660: the z790 queue + the size controls (`plan_vine2.py`, `run_vine2.sh`)

z790 cannot be reached, so its queue trains on vine. Run 1 (`plan.py`) and the z790 files are not touched;
run 2 has its own state folder (`unattended/state/vine2/`) and its own autorestart line.

**Part 1, trained here** on vine's face (`face_keypoints_normalized_v4`). Reference: R 700-702 and BH 727-729
from run 1 (same machine, same face).

| arm | change against R | runs (multistream_bilstm) |
|---|---|---|
| EF | early fusion, shared branch 768 wide | 730-732 |
| EF256 | early fusion, shared branch 256 wide (size control) | 733-735 |
| EFBH | early fusion without the face (partner of BH) | 736-738 |
| SH5 | + sign head + cascade, detached | 739-741 |
| SH4 | + sign head + cascade | 742-744 |

15 runs, ~30 GPU hours.

**Part 2, evaluated only** (runs first, ~1-2 h): the size controls, trained on z790 on the final split (in git) but
never compared. Face runs get an alias that reads vine's face, as X did (X gave exactly the z790 numbers).
Reference: X 791-793 (491-493 weights).

| group | z790 runs | evaluated as |
|---|---|---|
| NBX: no branch MLPs | multistream_bilstm 494-496 | multistream_bilstm 794-796 |
| EFJX: old early fusion, BiLSTM 128 | bilstm_2023 352-354 | bilstm_2023 794-796 |
| SZEFX: old early fusion, BiLSTM 256 (size-matched) | bilstm_2023 355-357 | bilstm_2023 797-799 |
| MORY: Moryossef et al. (2023) | bilstm_2023 346-348 | as is |
| SZMS: MORY with BiLSTM 256 (size-matched) | bilstm_2023 349-351 | as is |
| MSB: feature-specific body + hands | multistream_bilstm 485-487 | as is |
| MSBH: feature-specific B+H | multistream_bilstm 488-490 | as is |

Ladder for the Moryossef gap: MORY → SZMS (BiLSTM width) → MSB (encoder, same inputs) → MSBH (+ HaMeR) → X (+ face).

Results: `evaluation_phrase/auto_compare/vine2/compare_summary.txt` (first version after part 2, final after part 1).

```bash
git pull                                       # NB 494-496 and bilstm_2023 346-357 checkpoints
git apply --check unattended_vine2.patch && git apply unattended_vine2.patch
conda activate sign-env
bash unattended/run_vine2.sh check             # READY?
bash unattended/start.sh vine2
bash unattended/start.sh vine2 --install-autorestart
bash unattended/start.sh vine2 --status        # later
```

### Run 2, phase 2: three more seeds for R, EF and SH4 (added 2026-12-15)

Same configs, seeds 314 / 1618 / 2718, trained on vine, interleaved by seed (a stop leaves the arms balanced):
Rb 745-747 (= R), EFb 748-750 (= EF), SH4b 751-753 (= SH4). 9 runs, ~18 GPU hours. The compare adds 6-seed
groups R6, EF6, SH46 (EF6 - R6, SH46 - R6; exact permutation p over 6 vs 6 seeds, smallest .002) and the new
seeds alone as a replication (EFb - Rb, SH4b - Rb; Rb - R = seed noise).

```bash
git apply --check more_seeds.patch && git apply more_seeds.patch
bash unattended/run_vine2.sh check           # READY? (lists Rb, EFb, SH4b)
bash unattended/start.sh vine2 --force       # run 2 had finished; --force starts it again (done runs are kept)
bash unattended/start.sh vine2 --install-autorestart
bash unattended/start.sh vine2 --status
```

## z790, 2026-12-15: replication of EF and SH4 with the v3 face (`plan_z790.py`, `run_z790.sh`)

vine trained EF and SH4 on its re-extracted face (run 2). z790 now trains only these two arms, on the original
v3 face, against 491-493 on the same machine: an independent replication (other machine, other face extraction).
EF 800-802, SH4 812-814 (seeds 42 / 123 / 2024), 6 runs, ~12 GPU hours. The face re-extraction and X are off
by default (`--with-v4` turns them on), so mediapipe and the raw videos are not needed.

Contrasts: EF - REF, SH4 - REF, SH4 - EF, EF - SZEF / EFJ / MORY / NB, SH4 - MORY, REF - MORY, REF - MSBH.
Results: `evaluation_phrase/auto_compare/z790/compare_summary.txt`.

```bash
git pull
git apply --check z790_replication.patch && git apply z790_replication.patch
conda activate sign-env
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
bash unattended/run_z790.sh check            # READY?
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
bash unattended/start.sh z790
bash unattended/start.sh z790 --install-autorestart
bash unattended/start.sh z790 --status
```

## 2026-12-17: size-matched early fusion EF256 on both machines (`ef256.patch`)

EF256 (shared MLP 256, 7.58M, size-matched to the proposed model) is now the main early-fusion arm.
- vine (run 2, phase 3): 3 more seeds (314 / 1618 / 2718), EF256b 754-756. Compare: EF256_6 - R6, EF256b - Rb.
- z790: EF256 803-805 (seeds 42 / 123 / 2024, v3 face) against 491-493. Compare: EF256 - REF, EF - EF256.
6 runs, ~12 GPU hours; the two machines can run at the same time.

```bash
git apply --check ef256.patch && git apply ef256.patch
# vine
bash unattended/run_vine2.sh check && bash unattended/start.sh vine2 --force && bash unattended/start.sh vine2 --install-autorestart
# z790
bash unattended/run_z790.sh check && bash unattended/start.sh z790 --force && bash unattended/start.sh z790 --install-autorestart
```
