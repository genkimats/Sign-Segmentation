"""
make_head_stream_v0.py -- head stream v0 (idea A) from the raw head-crop face files, no video pass.

Why: the v3 face stream is centred on the eyes, scaled by the inter-ocular distance and roll-aligned, so
head position and roll are removed and yaw / pitch only show as distortion of the face points; the body
stream sees the head through a few pose points. This file gives the head its own small stream.

Input : processed_data/face_keypoints_crop/<doc>_1a1.npy (or <doc>_A.npy)   (T, 83, 3) from
        extract_face_keypoints_crop.py: x / width, y / height (full frame), z * crop width / width;
        undetected frames are zero; _detection/<same name>.npy (T,) bool
   or : --from-v4 processed_data/face_v4 (extract_face_v4.py): the same 83 points (first 83 columns), already in
        pixels -- the same procedure, so the same features (used on vine-B660, which has no v3 crop files)
Output: processed_data/cues_head_v0/<doc>_A.npy  (T, 9) float16, + _names.json, _scales.json, _report.json

Channels (per frame, from the 83 saved points; MediaPipe 33 / 263 outer eye corners, 133 / 362 inner,
61 / 291 mouth corners; pixels = x * width, y * height, z * width):
  head_x, head_y        centre of the four eye corners, in units of the video's median 3D inter-ocular distance
  head_size             log 3D inter-ocular distance (leaning towards / away from the camera)
  head_roll             angle of the outer-eye-corner line in the image (rad)
  head_yaw_z            atan2(depth difference, image distance) of the outer eye corners (rad)
  head_yaw_ratio        log(width of one eye / width of the other) (foreshortening)
  head_pitch_z          atan2(depth difference, image distance) from the eye centre to the mouth-corner centre
  head_pitch_ratio      log(eye-to-mouth distance / 3D inter-ocular distance) (foreshortening; weak)
  head_detected         1 where the face was really detected
Every channel except head_detected minus its video median (over detected frames); gaps of <= 25 frames
(0.5 s) are interpolated, longer gaps are 0 (= the video median); then divided by a robust scale per
channel from the TRAINING videos only (1.4826 x median |value|, _scales.json) and clipped to +-8.

    python data_processing/make_head_stream_v0.py --workers 8
    python data_processing/make_head_stream_v0.py --from-v4 processed_data/face_v4 --workers 8
"""
import argparse
import json
import multiprocessing as mproc
import os
import shutil
import sys
import zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.face_subsets import SAVED_FACE_INDICES  # noqa: E402
import stream_build_utils as U  # noqa: E402

IN_DIR = "processed_data/face_keypoints_crop"
OUT_DIR = "processed_data/cues_head_v0"
NAMES = ["head_x", "head_y", "head_size", "head_roll", "head_yaw_z", "head_yaw_ratio",
         "head_pitch_z", "head_pitch_ratio", "head_detected"]
POS = {raw: i for i, raw in enumerate(SAVED_FACE_INDICES)}
L_OUT, L_IN, R_IN, R_OUT = POS[33], POS[133], POS[362], POS[263]
M_L, M_R = POS[61], POS[291]
CLIP = 8.0


def head_features(raw, det, width, height):
    """raw (T, 83, 3) crop file, det (T,) bool -> (T, 8) features (not median-subtracted), good (T,)."""
    P = raw.astype(np.float64) * np.array([width, height, width])            # pixels (z in width units)
    nonzero = np.any(raw.reshape(len(raw), -1) != 0, axis=1)
    lo, li, ri, ro = P[:, L_OUT], P[:, L_IN], P[:, R_IN], P[:, R_OUT]
    eye_c = (lo + li + ri + ro) / 4.0
    mouth_c = (P[:, M_L] + P[:, M_R]) / 2.0
    d = ro - lo                                                              # outer corner to outer corner
    iod2 = np.linalg.norm(d[:, :2], axis=1)
    iod3 = np.linalg.norm(d, axis=1)
    w_l = np.linalg.norm((li - lo)[:, :2], axis=1)
    w_r = np.linalg.norm((ro - ri)[:, :2], axis=1)
    em = mouth_c - eye_c
    em2 = np.linalg.norm(em[:, :2], axis=1)
    good = det & nonzero & (iod2 > 1.0) & (w_l > 0.2) & (w_r > 0.2) & (em2 > 0.5)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats = np.stack([
            eye_c[:, 0],                                   # x (scaled to IOD units below)
            eye_c[:, 1],                                   # y
            np.log(np.maximum(iod3, 1e-6)),                # size
            np.arctan2(d[:, 1], d[:, 0]),                  # roll
            np.arctan2(d[:, 2], np.maximum(iod2, 1e-6)),   # yaw (depth)
            np.log(np.maximum(w_l, 1e-6) / np.maximum(w_r, 1e-6)),   # yaw (eye widths)
            np.arctan2(em[:, 2], np.maximum(em2, 1e-6)),   # pitch (depth)
            np.log(np.maximum(em2, 1e-6) / np.maximum(iod3, 1e-6)),  # pitch (foreshortening)
        ], axis=1)
    feats[~good] = 0.0
    iod_med = float(np.median(iod3[good])) if good.any() else float("nan")
    return feats, good, iod_med


def center(feats, good, iod_med):
    """Per-video median subtraction (x, y also divided by the median 3D IOD), gap filling."""
    f = feats.copy()
    f[:, 0:2] /= iod_med
    med = np.median(f[good], axis=0)
    f -= med
    f[:, 3] = U.wrap_angle(f[:, 3])                                         # roll
    f[~good] = 0.0
    return U.fill_gaps(f, good, max_gap=25)


def load_v4(v4_dir, vid):
    """(T, 83, 3) pixels (x, y, z = MediaPipe z x crop width) and detection from extract_face_v4.py."""
    p = os.path.join(v4_dir, vid + ".npy")
    if not os.path.exists(p):
        return None, None
    rel = np.load(p)[:, :len(SAVED_FACE_INDICES)].astype(np.float64)
    origin = np.load(os.path.join(v4_dir, "_origin", vid + ".npy")).astype(np.float64)
    det = np.load(os.path.join(v4_dir, "_detection", vid + ".npy")).astype(bool)
    raw = rel + origin[:, None]
    raw[~det] = 0.0
    return raw, det


def pass1(job):
    vid, in_dir, tmp_dir, sample_n, is_train, from_v4 = job
    if from_v4:
        raw, det = load_v4(in_dir, vid)
        if raw is None:
            return vid, {"status": "not_extracted"}, None
        (w, h), size_ok = (1.0, 1.0), True                      # already pixels
    else:
        src = U.find_file(in_dir, vid)
        if src is None:
            return vid, {"status": "no_crop_file"}, None
        raw = np.load(src)
        if raw.ndim != 3 or raw.shape[1] != len(SAVED_FACE_INDICES) or raw.shape[2] < 3:
            return vid, {"status": f"bad_shape {raw.shape}"}, None
        dp = U.find_file(in_dir, vid, "_detection")
        det = np.load(dp).astype(bool)[:len(raw)] if dp else np.any(raw.reshape(len(raw), -1) != 0, axis=1)
        if len(det) < len(raw):
            det = np.r_[det, np.zeros(len(raw) - len(det), bool)]
        (w, h), size_ok = U.frame_size(vid)
    feats, good, iod_med = head_features(raw, det, w, h)
    info = {"status": "ok", "frames": int(len(raw)), "detected": round(float(good.mean()), 4),
            "median_iod_px": round(iod_med, 2) if good.any() else None, "frame_size": [w, h],
            "frame_size_from_video": bool(size_ok)}
    if not good.any():
        out = np.zeros((len(raw), len(NAMES) - 1), dtype=np.float32)
        info["status"] = "no_face_detected (all zeros)"
    else:
        out = center(feats, good, iod_med).astype(np.float32)
    np.save(os.path.join(tmp_dir, f"{vid}.npy"), out)
    np.save(os.path.join(tmp_dir, f"{vid}_good.npy"), good)
    sample = U.sample_rows(out, good, sample_n, seed=zlib.crc32(vid.encode())) if is_train else None
    return vid, info, sample


def pass2(job):
    vid, tmp_dir, out_dir, scales = job
    f = np.load(os.path.join(tmp_dir, f"{vid}.npy"))
    good = np.load(os.path.join(tmp_dir, f"{vid}_good.npy"))
    f = np.clip(f / scales[None, :], -CLIP, CLIP)
    out = np.concatenate([f, good[:, None].astype(np.float32)], axis=1).astype(np.float16)
    U.save_atomic(os.path.join(out_dir, f"{vid}.npy"), out)
    return vid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=IN_DIR)
    ap.add_argument("--from-v4", default=None, metavar="DIR",
                    help="read the 83 points from the v4 re-extraction (e.g. processed_data/face_v4) instead")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--split-file", default=U.SPLIT_FILE)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--samples-per-video", type=int, default=3000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if os.path.exists(os.path.join(args.out_dir, "_names.json")) and \
            not os.path.exists(os.path.join(args.out_dir, "_INCOMPLETE")) and not args.overwrite:
        print(f"{args.out_dir} is complete already (use --overwrite to rebuild)")
        return 0
    if args.from_v4:
        args.in_dir = args.from_v4
    if not os.path.isdir(args.in_dir):
        print(f"ERROR: {args.in_dir} not found (run extract_face_keypoints_crop.py or extract_face_v4.py first)")
        return 2
    U.mark_incomplete(args.out_dir)
    tmp_dir = os.path.join(args.out_dir, "_unscaled")
    os.makedirs(tmp_dir, exist_ok=True)
    splits = U.split_videos(args.split_file)
    train = set(splits.get("train", []))
    vids = U.all_split_videos(args.split_file)
    jobs = [(v, args.in_dir, tmp_dir, args.samples_per_video, v in train, bool(args.from_v4)) for v in vids]
    report, samples = {}, []
    with mproc.get_context("spawn").Pool(args.workers) as pool:
        for i, (vid, info, sample) in enumerate(pool.imap_unordered(pass1, jobs), 1):
            report[vid] = info
            if sample is not None and len(sample):
                samples.append(sample)
            if i % 50 == 0 or i == len(jobs):
                print(f"  pass 1: {i}/{len(jobs)}", flush=True)
    if not samples:
        print("ERROR: no detected frame in any training video -- nothing to scale with")
        return 2
    scales = U.robust_scale(np.concatenate(samples, axis=0))
    ok = [v for v in vids if report[v]["status"].startswith(("ok", "no_face"))]
    with mproc.get_context("spawn").Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(pass2, [(v, tmp_dir, args.out_dir, scales) for v in ok]), 1):
            if i % 100 == 0 or i == len(ok):
                print(f"  pass 2: {i}/{len(ok)}", flush=True)
    U.write_json(os.path.join(args.out_dir, "_names.json"), NAMES)
    U.write_json(os.path.join(args.out_dir, "_scales.json"),
                 {"channels": NAMES[:-1], "scales": [float(s) for s in scales], "clip": CLIP,
                  "fitted_on": "train split detected frames", "split_file": args.split_file,
                  "source": args.in_dir})
    U.write_json(os.path.join(args.out_dir, "_report.json"), report)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    missing = sorted(v for v in vids if not report[v]["status"].startswith(("ok", "no_face")))
    no_size = sum(1 for v in ok if not report[v].get("frame_size_from_video", True))
    print(f"wrote {len(ok)} files to {args.out_dir}; {len(missing)} videos without a crop file"
          + (f" (e.g. {missing[:5]})" if missing else ""))
    if no_size:
        print(f"note: {no_size} videos had no raw video here -> frame size {U.DEFAULT_FRAME_SIZE} assumed")
    print("scales:", {n: round(float(s), 4) for n, s in zip(NAMES, scales)})
    U.mark_complete(args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
