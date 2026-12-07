"""
stream_build_utils.py -- shared helpers for the new per-frame streams (head stream v0 / v4, neutral face,
frontalized face, blendshape cue files): video lists, file names, frame sizes, gap filling, train-only
robust scaling and safe (atomic, resumable) writes. numpy only (cv2 optional, for the frame size).

Conventions (as the dataset loader expects them):
  - one file per participant video, named <doc>_A.npy / <doc>_B.npy (the raw videos are <doc>_1a1 / _1b1)
  - cue files: (T, C) float16 + <dir>/_names.json (cue_set "file"); T = frames of the source face file,
    which is also what the v3 face stream uses, so the same videos are loaded as for the reference
  - a folder that is still being built holds a file _INCOMPLETE (unattended/plan.py waits for it to go)
"""
import json
import os

import numpy as np

SPLIT_FILE = "dataset_splits.json"
RAW_VIDEO_DIR = "raw_data/videos"
DEFAULT_FRAME_SIZE = (640.0, 360.0)        # Public DGS Corpus participant videos
STEM_SUFFIX = {"A": "1a1", "B": "1b1"}


def split_videos(split_file=SPLIT_FILE):
    """{split: [video ids]} with ids like 1176566_A (no extension)."""
    with open(split_file) as f:
        d = json.load(f)
    return {k: [v.replace(".npy", "").replace(".pt", "") for v in vs] for k, vs in d.items()}


def all_split_videos(split_file=SPLIT_FILE):
    seen, out = set(), []
    for vs in split_videos(split_file).values():
        for v in vs:
            if v not in seen:
                seen.add(v)
                out.append(v)
    return out


def stem_of(vid):
    """1176566_A -> 1176566_1a1 (raw video / raw crop file name)."""
    doc, p = vid.rsplit("_", 1)
    return f"{doc}_{STEM_SUFFIX[p]}"


def find_file(folder, vid, sub=None):
    """<folder>[/sub]/<vid>.npy, or the same under the raw stem (<doc>_1a1.npy); None if neither exists."""
    base = os.path.join(folder, sub) if sub else folder
    for name in (vid, stem_of(vid)):
        p = os.path.join(base, f"{name}.npy")
        if os.path.exists(p):
            return p
    return None


_SIZE_CACHE = {}


def frame_size(vid, video_dir=RAW_VIDEO_DIR):
    """(width, height) of the raw video, or DEFAULT_FRAME_SIZE (and False) when it is not on this machine."""
    if vid in _SIZE_CACHE:
        return _SIZE_CACHE[vid]
    out = (DEFAULT_FRAME_SIZE, False)
    try:
        import cv2
        for ext in (".mp4", ".avi", ".mov", ".mkv"):
            p = os.path.join(video_dir, stem_of(vid) + ext)
            if os.path.exists(p):
                cap = cv2.VideoCapture(p)
                w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                cap.release()
                if w > 0 and h > 0:
                    out = ((float(w), float(h)), True)
                break
    except ImportError:
        pass
    _SIZE_CACHE[vid] = out
    return out


def fill_gaps(x, good, max_gap=25):
    """x: (T, ...) float. Frames with good=False are linearly interpolated from the nearest good frames
    when the gap is at most max_gap frames, and set to 0 otherwise (also before the first / after the last
    good frame if that stretch is longer than max_gap; shorter edge stretches take the nearest value)."""
    x = np.asarray(x, dtype=np.float64).copy()
    T = len(good)
    idx = np.flatnonzero(good)
    if len(idx) == 0:
        return np.zeros_like(x)
    if len(idx) == T:
        return x
    flat = x.reshape(T, -1)
    t = np.arange(T)
    for c in range(flat.shape[1]):
        flat[:, c] = np.interp(t, idx, flat[idx, c])
    # zero the long gaps
    bad = ~np.asarray(good, dtype=bool)
    start = None
    for i in range(T + 1):
        b = bad[i] if i < T else False
        if b and start is None:
            start = i
        elif not b and start is not None:
            if i - start > max_gap:
                flat[start:i] = 0.0
            start = None
    return flat.reshape(x.shape)


def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def robust_scale(samples, floor=1e-6):
    """Per-channel 1.4826 x median |v| of median-subtracted TRAIN samples (n, C) -> (C,) scales (1 if ~0)."""
    s = 1.4826 * np.median(np.abs(samples), axis=0)
    return np.where(s > floor, s, 1.0)


def sample_rows(x, mask, n, seed):
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return np.zeros((0, x.shape[1]), dtype=np.float32)
    if len(rows) > n:
        rows = np.random.default_rng(seed).choice(rows, n, replace=False)
    return x[rows].astype(np.float32)


def save_atomic(path, arr):
    tmp = path[:-4] + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def mark_incomplete(folder):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "_INCOMPLETE"), "w") as f:
        f.write("being built; delete this file only if you know the folder is complete\n")


def mark_complete(folder):
    p = os.path.join(folder, "_INCOMPLETE")
    if os.path.exists(p):
        os.remove(p)
