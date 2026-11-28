"""
extract_face_keypoints_crop.py -- face landmarks on an upscaled HEAD CROP instead of the full frame.

Why: in the 640x360 corpus videos the face is ~40 px wide, too small for the FaceLandmarker's short-range
face detector. face_detect_probe.py: full frame 0-22% of frames detected, the same frames cropped to the
central top region and upscaled 3x 91-100%. extract_face_keypoints.py missed the face in >90% of frames in
122 of 498 training videos (all 117xxxx / most 118xxxx recordings).

Per frame (IMAGE mode, the detection settings of extract_face_keypoints.py):
  1. if the face was found in the previous frame: a square crop around it (side = --track-scale x the
     previous face height, at least 96 px), upscaled to ~480 px
  2. otherwise, or if 1 misses: the fixed region of the probe (middle 50% width, top 50% height), x3
  3. if both miss: the full frame (as before)
Landmarks are mapped back to FULL-FRAME normalized coordinates (x / width, y / height), so the output is a
drop-in replacement for processed_data/face_keypoints (same 83 points, same order; z kept as returned).
Undetected frames are left at zero -- NOT forward-filled -- and the real detection mask is saved in
_detection/, which normalize_face_keypoints_v2.py reads.

Output: processed_data/face_keypoints_crop/<video stem>.npy  (T, 83, 3) float32
        processed_data/face_keypoints_crop/_detection/<video stem>.npy  (T,) bool
        processed_data/face_keypoints_crop/_report.json (detected share per video, which crop found it)

    python data_processing/extract_face_keypoints_crop.py --workers 8                  # all videos
    python data_processing/extract_face_keypoints_crop.py --only 1179224_A 1176566_B   # a quick check
    python data_processing/extract_face_keypoints_crop.py --split-file dataset_splits.json   # split videos only
Then normalize and rename (see the bottom of this docstring):
    python data_processing/normalize_face_keypoints_v2.py --input-dir processed_data/face_keypoints_crop \
           --output-dir processed_data/face_keypoints_normalized_v3 --workers 8
    python data_processing/extract_face_keypoints_crop.py --rename-dir processed_data/face_keypoints_normalized_v3
(the normalizer needs the video stem to find the frame size; training needs <doc>_A / <doc>_B names)
"""
import argparse
import glob
import json
import multiprocessing as mproc
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from src.face_subsets import SAVED_FACE_INDICES  # noqa: E402  (vertex order of the saved 83-point files)

VIDEO_DIR = "raw_data/videos"
OUT_DIR = "processed_data/face_keypoints_crop"
MODEL = "face_landmarker.task"
SUFFIX = {"_1a1": "_A", "_1b1": "_B"}
TARGET = 480          # crop side after upscaling (px)


def stem_of(vid):
    d, p = vid.rsplit("_", 1)
    return f"{d}_{'1a1' if p == 'A' else '1b1'}"


def detect(fl, mp, cv2, frame, box):
    """box = (x0, y0, x1, y1) in pixels. Returns (83, 3) landmarks in full-frame normalized coords or None,
    and the face height in pixels."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, None
    crop = frame[y0:y1, x0:x1]
    k = max(1.0, TARGET / max(crop.shape[:2]))
    if k > 1.0:
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not r.face_landmarks:
        return None, None
    lm = r.face_landmarks[0]
    cw, ch = x1 - x0, y1 - y0
    pts = np.array([[(x0 + lm[i].x * cw) / W, (y0 + lm[i].y * ch) / H, lm[i].z * cw / W]
                    for i in SAVED_FACE_INDICES], dtype=np.float32)
    ys = np.array([p.y for p in lm]) * ch
    return pts, float(ys.max() - ys.min())


def process(job):
    vpath, out_path, det_path, track_scale, model = job
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    opt = mp_vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=model),
                                          running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
                                          min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
    cap = cv2.VideoCapture(vpath)
    frames, det, used = [], [], {"track": 0, "fixed": 0, "full": 0}
    prev = None                                   # (cx, cy, face_h) in pixels
    with mp_vision.FaceLandmarker.create_from_options(opt) as fl:
        while True:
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
            pts = None
            for name, box in tries:
                pts, fh = detect(fl, mp, cv2, frame, box)
                if pts is not None:
                    used[name] += 1
                    prev = (pts[:, 0].mean() * W, pts[:, 1].mean() * H, fh)
                    break
            if pts is None:
                prev = None
                pts = np.zeros((len(SAVED_FACE_INDICES), 3), dtype=np.float32)
            frames.append(pts)
            det.append(prev is not None)
    cap.release()
    if not frames:
        return os.path.basename(out_path), None
    np.save(out_path + ".tmp.npy", np.stack(frames))
    np.save(det_path, np.array(det))
    os.replace(out_path + ".tmp.npy", out_path)
    n = len(det)
    return os.path.basename(out_path), {"frames": n, "detected": round(float(np.mean(det)), 4),
                                        **{k: round(v / n, 4) for k, v in used.items()}}


def rename_dir(d):
    n = 0
    for sub in (d, os.path.join(d, "_detection")):
        for p in glob.glob(os.path.join(sub, "*.npy")):
            base = os.path.basename(p)
            for a, b in SUFFIX.items():
                if base.endswith(a + ".npy"):
                    os.replace(p, os.path.join(sub, base[: -len(a + ".npy")] + b + ".npy"))
                    n += 1
    print(f"renamed {n} files in {d} (and _detection/)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="videos as <doc>_A / <doc>_B")
    ap.add_argument("--split-file", default=None, help="only the videos of this split file")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--track-scale", type=float, default=2.5, help="crop side = this x previous face height")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--rename-dir", default=None, help="rename <doc>_1a1/_1b1.npy -> <doc>_A/_B.npy and stop")
    args = ap.parse_args()
    if args.rename_dir:
        rename_dir(args.rename_dir)
        return 0

    os.makedirs(os.path.join(args.out_dir, "_detection"), exist_ok=True)
    if args.only:
        stems = [stem_of(v) for v in args.only]
    elif args.split_file:
        with open(args.split_file) as f:
            stems = sorted({stem_of(v.replace(".npy", "")) for vs in json.load(f).values() for v in vs})
    else:
        stems = sorted({os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))
                        if p.endswith(("_1a1.mp4", "_1b1.mp4"))})
    jobs = []
    for s in stems:
        vp = os.path.join(VIDEO_DIR, s + ".mp4")
        out = os.path.join(args.out_dir, s + ".npy")
        if not os.path.exists(vp):
            print(f"{s}: no video")
        elif not os.path.exists(out):
            jobs.append((vp, out, os.path.join(args.out_dir, "_detection", s + ".npy"), args.track_scale,
                         os.path.abspath(args.model)))
    print(f"{len(stems)} videos, {len(stems) - len(jobs)} done already, {len(jobs)} to run with {args.workers} workers")
    rep_path = os.path.join(args.out_dir, "_report.json")
    report = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    t0 = time.time()
    with mproc.get_context("spawn").Pool(args.workers) as pool:
        for i, (name, info) in enumerate(pool.imap_unordered(process, jobs), 1):
            report[name] = info
            el = time.time() - t0
            print(f"[{i}/{len(jobs)}] {name}: {info}  (left ~{el / i * (len(jobs) - i) / 60:.0f} min)", flush=True)
            with open(rep_path, "w") as f:
                json.dump(report, f, indent=1)
    done = [v for v in report.values() if v]
    if done:
        print(f"\ndetected share: median {np.median([v['detected'] for v in done]):.3f}, "
              f"min {min(v['detected'] for v in done):.3f} over {len(done)} videos")
    return 0


if __name__ == "__main__":
    sys.exit(main())