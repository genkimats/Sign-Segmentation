"""
make_neutral_face.py -- neutral-face subtraction (idea E): every face point minus its video median.

Why: signers' face shapes (e.g. the brow-to-eye distance) differ by more than a brow raise. Removing each
video's resting face (the median over the frames where the face was detected) leaves only the movement,
which should transfer better to unseen signers. Nothing else changes: same 83 points, same order, same
units (inter-ocular distance), so the model reads the folder like any face_dir.

Input : processed_data/face_keypoints_normalized_v3/<video>.npy  (T, 83, 2) float32 (+ _detection/)
Output: processed_data/face_keypoints_neutral_v3/<video>.npy     (T, 83, 2) float32 (+ _detection/ copied)

    python data_processing/make_neutral_face.py
    python data_processing/make_neutral_face.py --in-dir processed_data/face_keypoints_frontal_v4 \
        --out-dir processed_data/face_keypoints_frontal_neutral_v4
"""
import argparse
import multiprocessing as mproc
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_build_utils as U  # noqa: E402

IN_DIR = "processed_data/face_keypoints_normalized_v3"
OUT_DIR = "processed_data/face_keypoints_neutral_v3"


def one(job):
    fname, in_dir, out_dir = job
    out_path = os.path.join(out_dir, fname)
    x = np.load(os.path.join(in_dir, fname))
    dp = os.path.join(in_dir, "_detection", fname)
    det = np.load(dp).astype(bool)[:len(x)] if os.path.exists(dp) else np.ones(len(x), bool)
    if len(det) < len(x):
        det = np.r_[det, np.zeros(len(x) - len(det), bool)]
    if not det.any():
        det = np.ones(len(x), bool)
    neutral = np.median(x[det], axis=0)                       # (83, 2) resting face of this video
    U.save_atomic(out_path, (x - neutral[None]).astype(np.float32))
    if os.path.exists(dp):
        shutil.copyfile(dp, os.path.join(out_dir, "_detection", fname))
    return fname, float(np.abs(x - neutral[None]).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=IN_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not os.path.isdir(args.in_dir):
        print(f"ERROR: {args.in_dir} not found")
        return 2
    done_marker = os.path.join(args.out_dir, "_SOURCE.txt")
    if os.path.exists(done_marker) and not os.path.exists(os.path.join(args.out_dir, "_INCOMPLETE")) \
            and not args.overwrite:
        print(f"{args.out_dir} is complete already (use --overwrite to rebuild)")
        return 0
    U.mark_incomplete(args.out_dir)
    os.makedirs(os.path.join(args.out_dir, "_detection"), exist_ok=True)
    files = sorted(f for f in os.listdir(args.in_dir) if f.endswith(".npy") and not f.startswith("_"))
    jobs = [(f, args.in_dir, args.out_dir) for f in files
            if args.overwrite or not os.path.exists(os.path.join(args.out_dir, f))]
    print(f"{len(files)} face files in {args.in_dir}, {len(jobs)} to write -> {args.out_dir}")
    with mproc.get_context("spawn").Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, jobs), 1):
            if i % 100 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    with open(done_marker, "w") as f:
        f.write(f"{args.in_dir} minus the per-video median face over detected frames (make_neutral_face.py)\n")
    U.mark_complete(args.out_dir)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
