"""
extract_face_v4.py -- face re-extraction on the head crop WITH blendshapes, transformation matrices,
rigid anchor points and irises (ideas A full / B / C of claude/encoder_ideas.md). Writes a NEW folder;
v3 (face_keypoints_crop, face_keypoints_normalized_v3) is never touched.

Detection is exactly that of extract_face_keypoints_crop.py (v3): per frame, IMAGE mode,
  1. a square crop around the previous frame's face (side = --track-scale x face height, >= 96 px), or
  2. the fixed probe region (middle 50 % width, top 50 % height), or
  3. the full frame,
each upscaled to ~480 px; so the 83 saved points match v3 up to MediaPipe's own determinism.

Output (processed_data/face_v4/), one file set per participant video, named <doc>_A / <doc>_B:
  <vid>.npy                (T, N, 3) float16  landmarks in full-frame PIXELS minus _origin (x right, y down,
                                              z = MediaPipe depth x crop width, same pixel scale as x)
  _origin/<vid>.npy        (T, 3) float32     per-frame origin (mean of the N points); 0 where undetected
  _blendshapes/<vid>.npy   (T, 52) float16    MediaPipe blendshape scores (0 where undetected)
  _matrix/<vid>.npy        (T, 4, 4) float32  facial transformation matrix (0 where undetected)
  _detection/<vid>.npy     (T,) bool
  _indices.json            MediaPipe index of each of the N columns: the 83 saved points (same order as
                           v3), the rigid anchors (nose 1 4 5 6 8 9 168 195 197, forehead 10 151, face
                           sides 127 234 356 454, chin 152) and the irises 468-477
  _blendshape_names.json, _report.json (detected share and which crop found the face, per video)
A video is finished when <vid>.npy exists (it is written last), so the script resumes where it stopped.

Unattended safety: worker processes raise their own OOM-kill priority (training is killed last), wait
while less than --min-free-gb of RAM is available, and a crashed worker pool is restarted with one worker
fewer (up to 5 times). Per-video errors are recorded in _report.json and do not stop the run.

    python data_processing/extract_face_v4.py --workers 6                       # every video of the split file
    python data_processing/extract_face_v4.py --check                           # 1 video, 150 frames, temp dir
    python data_processing/extract_face_v4.py --only 1179224_A --frames 500
"""
import argparse
import concurrent.futures as cf
from concurrent.futures.process import BrokenProcessPool
import json
import multiprocessing as mproc
import os
import sys
import tempfile
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.face_subsets import SAVED_FACE_INDICES  # noqa: E402
import stream_build_utils as U  # noqa: E402

VIDEO_DIR = U.RAW_VIDEO_DIR
OUT_DIR = "processed_data/face_v4"
MODEL = "face_landmarker.task"
TARGET = 480
ANCHORS = [1, 4, 5, 6, 8, 9, 168, 195, 197, 10, 151, 127, 234, 356, 454, 152]
IRISES = list(range(468, 478))
V4_INDICES = list(SAVED_FACE_INDICES) + [i for i in ANCHORS if i not in SAVED_FACE_INDICES] + IRISES
N_BLEND = 52
SUBDIRS = ("_origin", "_blendshapes", "_matrix", "_detection")


def find_model(path):
    for p in (path, os.path.join(REPO, path), os.path.join(REPO, "data_processing", os.path.basename(path)),
              os.path.join(REPO, "models", os.path.basename(path))):
        if os.path.exists(p):
            return os.path.abspath(p)
    return None


def video_path(vid, video_dir=VIDEO_DIR):
    for ext in (".mp4", ".avi", ".mov", ".mkv"):
        p = os.path.join(video_dir, U.stem_of(vid) + ext)
        if os.path.exists(p):
            return p
    return None


def mem_available_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def _worker_init():
    try:                                    # the OOM killer takes an extraction worker before the training
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("600")
    except OSError:
        pass
    try:
        os.nice(5)
    except OSError:
        pass


def detect(fl, mp, cv2, frame, box):
    """box (x0, y0, x1, y1) px -> (pts (478, 3) full-frame px, blendshapes (52,), matrix (4, 4), face height)
    or None."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    crop = frame[y0:y1, x0:x1]
    k = max(1.0, TARGET / max(crop.shape[:2]))
    if k > 1.0:
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not r.face_landmarks:
        return None
    lm = r.face_landmarks[0]
    cw, ch = x1 - x0, y1 - y0
    pts = np.array([[x0 + p.x * cw, y0 + p.y * ch, p.z * cw] for p in lm], dtype=np.float64)
    bs = np.zeros(N_BLEND, dtype=np.float32)
    names = None
    if r.face_blendshapes:
        cats = r.face_blendshapes[0][:N_BLEND]
        bs[:len(cats)] = [c.score for c in cats]
        names = [c.category_name for c in cats]
    mat = np.zeros((4, 4), dtype=np.float32)
    if r.facial_transformation_matrixes:
        mat = np.asarray(r.facial_transformation_matrixes[0], dtype=np.float32).reshape(4, 4)
    return pts, bs, mat, float(pts[:, 1].max() - pts[:, 1].min()), names


def process(job):
    vid, vpath, out_dir, track_scale, model, max_frames, min_free_gb = job
    try:
        waited = 0
        while (mem_available_gb() or 1e9) < min_free_gb and waited < 3600:
            time.sleep(30)
            waited += 30
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        opt = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model),
            running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        cap = cv2.VideoCapture(vpath)
        pts_l, org_l, bs_l, mat_l, det_l = [], [], [], [], []
        used = {"track": 0, "fixed": 0, "full": 0}
        names = None
        prev = None
        n_idx = len(V4_INDICES)
        with mp_vision.FaceLandmarker.create_from_options(opt) as fl:
            while True:
                if max_frames and len(det_l) >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                H, W = frame.shape[:2]
                tries = []
                if prev is not None:
                    s = max(96.0, track_scale * prev[2]) / 2
                    tries.append(("track", (prev[0] - s, prev[1] - s, prev[0] + s, prev[1] + s)))
                tries.append(("fixed", (W / 4, 0, 3 * W / 4, H / 2)))
                tries.append(("full", (0, 0, W, H)))
                res = None
                for name, box in tries:
                    res = detect(fl, mp, cv2, frame, box)
                    if res is not None:
                        used[name] += 1
                        break
                if res is None:
                    prev = None
                    pts_l.append(np.zeros((n_idx, 3), np.float16))
                    org_l.append(np.zeros(3, np.float32))
                    bs_l.append(np.zeros(N_BLEND, np.float16))
                    mat_l.append(np.zeros((4, 4), np.float32))
                    det_l.append(False)
                    continue
                pts, bs, mat, fh, nm = res
                names = names or nm
                saved = pts[V4_INDICES]
                # tracking state exactly as v3: centre of the 83 saved points, face height of all 478
                c83 = pts[SAVED_FACE_INDICES]
                prev = (c83[:, 0].mean(), c83[:, 1].mean(), fh)
                origin = saved.mean(axis=0)
                pts_l.append((saved - origin).astype(np.float16))
                org_l.append(origin.astype(np.float32))
                bs_l.append(bs.astype(np.float16))
                mat_l.append(mat)
                det_l.append(True)
        cap.release()
        n = len(det_l)
        if n == 0:
            return vid, {"status": "no_frames_read"}, None
        base = os.path.join(out_dir, vid + ".npy")
        U.save_atomic(os.path.join(out_dir, "_origin", vid + ".npy"), np.stack(org_l))
        U.save_atomic(os.path.join(out_dir, "_blendshapes", vid + ".npy"), np.stack(bs_l))
        U.save_atomic(os.path.join(out_dir, "_matrix", vid + ".npy"), np.stack(mat_l))
        U.save_atomic(os.path.join(out_dir, "_detection", vid + ".npy"), np.array(det_l))
        U.save_atomic(base, np.stack(pts_l))                    # last: marks the video as finished
        return vid, {"status": "ok", "frames": n, "detected": round(float(np.mean(det_l)), 4),
                     **{k: round(v / n, 4) for k, v in used.items()}}, names
    except Exception as e:                                     # noqa: BLE001  (one bad video must not stop the run)
        return vid, {"status": f"error: {type(e).__name__}: {e}"}, None


def run_pool(jobs, workers, report, rep_path, names_path, attempt_limit=5):
    pending = {j[0]: j for j in jobs}
    crashes = 0
    t0 = time.time()
    done_n = 0
    while pending and crashes <= attempt_limit:
        w = max(1, workers - crashes)
        try:
            with cf.ProcessPoolExecutor(max_workers=w, mp_context=mproc.get_context("spawn"),
                                        initializer=_worker_init) as ex:
                futs = {ex.submit(process, j): vid for vid, j in pending.items()}
                for fut in cf.as_completed(futs):
                    vid, info, names = fut.result()
                    pending.pop(vid, None)
                    report[vid] = info
                    done_n += 1
                    if names and not os.path.exists(names_path):
                        U.write_json(names_path, names)
                    el = time.time() - t0
                    left = len(pending)
                    print(f"[{done_n}/{done_n + left}] {vid}: {info}  (left ~{el / done_n * left / 60:.0f} min)",
                          flush=True)
                    U.write_json(rep_path, report)
        except BrokenProcessPool as e:
            crashes += 1
            print(f"worker pool crashed ({e}); restarting with {max(1, workers - crashes)} worker(s), "
                  f"{len(pending)} video(s) left", flush=True)
            time.sleep(60)
    return pending


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="videos as <doc>_A / <doc>_B")
    ap.add_argument("--split-file", default=U.SPLIT_FILE)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2 - 1))
    ap.add_argument("--track-scale", type=float, default=2.5)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--frames", type=int, default=0, help="stop after this many frames per video (tests only)")
    ap.add_argument("--min-free-gb", type=float, default=6.0, help="a worker waits while less RAM is available")
    ap.add_argument("--check", action="store_true", help="1 video x 150 frames into a temp dir, print, exit")
    args = ap.parse_args()

    model = find_model(args.model)
    if model is None:
        print(f"ERROR: {args.model} not found (the MediaPipe face landmarker model used for v3)")
        return 2
    vids = args.only or U.all_split_videos(args.split_file)
    if args.check:
        vids = [v for v in (args.only or U.split_videos(args.split_file).get("val", [])) if video_path(v)][:1]
        if not vids:
            print(f"ERROR: no raw video of the split found in {VIDEO_DIR}")
            return 2
        args.frames = args.frames or 150
        args.out_dir = tempfile.mkdtemp(prefix="face_v4_check_")
    for sub in SUBDIRS:
        os.makedirs(os.path.join(args.out_dir, sub), exist_ok=True)
    U.write_json(os.path.join(args.out_dir, "_indices.json"),
                 {"indices": V4_INDICES, "n_saved83": len(SAVED_FACE_INDICES), "anchors": ANCHORS,
                  "irises": IRISES, "units": "full-frame pixels minus _origin; z = MediaPipe z x crop width"})
    rep_path = os.path.join(args.out_dir, "_report.json")
    names_path = os.path.join(args.out_dir, "_blendshape_names.json")
    report = {}
    if os.path.exists(rep_path):
        with open(rep_path) as f:
            report = json.load(f)
    jobs, no_video = [], []
    for v in vids:
        vp = video_path(v)
        if vp is None:
            no_video.append(v)
            continue
        if os.path.exists(os.path.join(args.out_dir, v + ".npy")):
            continue
        jobs.append((v, vp, args.out_dir, args.track_scale, model, args.frames, args.min_free_gb))
    print(f"{len(vids)} videos: {len(vids) - len(jobs) - len(no_video)} done already, {len(jobs)} to run "
          f"with {args.workers} workers, {len(no_video)} without a raw video"
          + (f" (e.g. {no_video[:5]})" if no_video else ""), flush=True)
    for v in no_video:
        report.setdefault(v, {"status": "no_video"})
    left = run_pool(jobs, args.workers, report, rep_path, names_path) if jobs else {}
    U.write_json(rep_path, report)
    ok = [v for v, r in report.items() if r.get("status") == "ok"]
    if ok:
        det = [report[v]["detected"] for v in ok]
        print(f"\nfinished {len(ok)} videos; detected share median {np.median(det):.3f}, min {min(det):.3f}")
    bad = {v: r["status"] for v, r in report.items() if r.get("status") not in ("ok",)}
    if bad:
        print(f"{len(bad)} videos not extracted, e.g. {list(bad.items())[:5]}")
    if args.check:
        v = vids[0]
        p = np.load(os.path.join(args.out_dir, v + ".npy"))
        b = np.load(os.path.join(args.out_dir, "_blendshapes", v + ".npy"))
        m = np.load(os.path.join(args.out_dir, "_matrix", v + ".npy"))
        d = np.load(os.path.join(args.out_dir, "_detection", v + ".npy"))
        print(f"CHECK {v}: points {p.shape} {p.dtype}, blendshapes {b.shape}, matrices {m.shape}, "
              f"detected {d.mean():.2f}, blendshape names {'ok' if os.path.exists(names_path) else 'MISSING'}")
        good = d.mean() > 0.5 and b[d].max() > 0 and np.abs(m[d]).sum() > 0
        print("CHECK", "OK" if good else "FAILED (no detections / no blendshapes / no matrices)")
        return 0 if good else 3
    n_done = sum(1 for v in vids if os.path.exists(os.path.join(args.out_dir, v + ".npy")))
    share = n_done / max(1, len(vids))
    print(f"extracted {n_done}/{len(vids)} videos ({share:.1%})")
    # the v4 arms can train when almost every video is there (the loader skips the rest, so report it)
    return 0 if share >= 0.98 else 4


if __name__ == "__main__":
    sys.exit(main())
