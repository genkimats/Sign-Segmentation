"""
make_v4_streams.py -- the head stream, the frontalized face and the blendshape cue file from the v4
re-extraction (extract_face_v4.py). Ideas A (full), B and C of claude/encoder_ideas.md.

One rigid fit per frame does two jobs. Per video, a reference shape of the rigid anchor points (nose 1 4 5
6 168 195 197, face sides 127 234 356 454, eye corners 33 133 263 362; brow / forehead / chin / mouth
points are left out because they move with expressions) is built by generalized Procrustes (median shape,
3 rounds). Each frame's anchors are then fitted to it (Umeyama: rotation + uniform scale + translation);
rotation, scale and translation are smoothed over time (Gaussian, sigma 1.5 frames) and frames whose fit
residual is > 5x the video median are treated as undetected.
  (a) the head pose of every frame relative to the signer's typical pose (yaw, pitch, roll, position, size)
  (b) face points with the head rotation removed (inverse fit), then normalized exactly like v2/v3
      (origin between the inner eye corners, eye line level, unit = median inter-ocular distance)

Outputs
  processed_data/cues_head_v4/<vid>.npy          (T, 7) float16: head_yaw, head_pitch, head_roll (rad),
                                                 head_x, head_y (median 3D inter-ocular distances), head_size
                                                 (log scale), head_detected. Video median subtracted, gaps
                                                 <= 25 frames interpolated (longer: 0), divided by a robust
                                                 scale from the TRAINING videos (_scales.json), clipped +-8.
  processed_data/cues_head_blend_v4/<vid>.npy    (T, 58) float16: the 7 head channels + 51 blendshape scores
                                                 named bs_<name> (MediaPipe's "_neutral" left out), raw 0..1
                                                 (gaps as above). cue_groups [["head_", ...], ["bs_", ...]]
                                                 gives each group its own encoder.
  processed_data/face_keypoints_frontal_v4/<vid>.npy  (T, 83, 2) float32 + _detection/ (drop-in face_dir)
  processed_data/face_keypoints_normalized_v4/<vid>.npy  (T, 83, 2) float32 + _detection/: the same 83 points
                                                 WITHOUT frontalization, normalized exactly like v3 (the v4
                                                 detection is the v3 head-crop procedure, so this is the v3 face
                                                 re-extracted on this machine; the face_dir of the reference)
  processed_data/face_v4/_head_raw/<vid>.npy     (T, 9) float32 for analyses (signal_check.py): yaw, pitch,
                                                 roll, x, y, log_scale, and the same three angles from
                                                 MediaPipe's transformation matrix (cross-check); NaN where
                                                 undetected; video median subtracted; not scaled.
  _report.json in cues_head_v4: per video detected share, fit residual, |corr| Umeyama vs MediaPipe angles

    python data_processing/make_v4_streams.py --workers 8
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
import stream_build_utils as U  # noqa: E402

V4_DIR = "processed_data/face_v4"
HEAD_DIR = "processed_data/cues_head_v4"
HEAD_BLEND_DIR = "processed_data/cues_head_blend_v4"
FRONTAL_DIR = "processed_data/face_keypoints_frontal_v4"
NORM_DIR = "processed_data/face_keypoints_normalized_v4"
RIGID = [1, 4, 5, 6, 168, 195, 197, 127, 234, 356, 454, 33, 133, 263, 362]
HEAD_NAMES = ["head_yaw", "head_pitch", "head_roll", "head_x", "head_y", "head_size", "head_detected"]
RAW_NAMES = ["yaw", "pitch", "roll", "x", "y", "log_scale", "mp_yaw", "mp_pitch", "mp_roll"]
CLIP = 8.0
SMOOTH_SIGMA = 1.5
BAD_FIT_FACTOR = 5.0


# ------------------------------------------------------------------------------------------- geometry
def umeyama(Q, P):
    """Batched similarity fit P_t ~ s_t R_t Q + t_t.  Q (N, 3) centred reference, P (T, N, 3).
    Returns R (T, 3, 3), s (T,), t (T, 3), rms residual (T,)."""
    muP = P.mean(axis=1)                                         # (T, 3)
    Pc = P - muP[:, None]
    varQ = (Q ** 2).sum(axis=1).mean()
    S = np.einsum("tni,nj->tij", Pc, Q) / Q.shape[0]             # (T, 3, 3) = cov(P, Q)
    U_, D, Vt = np.linalg.svd(S)
    d = np.sign(np.linalg.det(U_) * np.linalg.det(Vt))
    E = np.repeat(np.eye(3)[None], len(P), axis=0)
    E[:, 2, 2] = d
    R = U_ @ E @ Vt
    s = np.einsum("ti,tii->t", D, E) / varQ
    t = muP                                                      # Q is centred
    fit = s[:, None, None] * np.einsum("tij,nj->tni", R, Q) + t[:, None]
    rms = np.sqrt(((P - fit) ** 2).sum(-1).mean(-1))
    return R, s, t, rms


def reference_shape(P, good, rounds=3):
    """Median shape of the good frames by generalized Procrustes; centred, RMS size 1."""
    X = P[good]
    Xc = X - X.mean(axis=1, keepdims=True)
    Xc /= np.sqrt((Xc ** 2).sum(-1).mean(-1))[:, None, None]
    Q = np.median(Xc, axis=0)
    for _ in range(rounds):
        Q = Q - Q.mean(axis=0)
        Q /= np.sqrt((Q ** 2).sum(-1).mean())
        R, s, t, _ = umeyama(Q, X)
        aligned = np.einsum("tji,tnj->tni", R, X - t[:, None]) / s[:, None, None]   # R^T (X - t) / s
        Q = np.median(aligned, axis=0)
    Q = Q - Q.mean(axis=0)
    return Q / np.sqrt((Q ** 2).sum(-1).mean())


def euler_zyx(R):
    """R = Rz(roll) Ry(yaw) Rx(pitch) -> yaw, pitch, roll (rad). Image axes: x right, y down, z depth."""
    yaw = np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0))
    pitch = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    roll = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    return yaw, pitch, roll


def smooth_rotations(R, good, sigma):
    """Gaussian smoothing of rotations (as rotation vectors) across good frames; returns (T, 3, 3)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    rv = np.zeros((len(R), 3))
    rv[good] = Rotation.from_matrix(R[good]).as_rotvec()
    rv = U.fill_gaps(rv, good, max_gap=10 ** 9)                   # interpolate, only to smooth across
    rv = gaussian_filter1d(rv, sigma, axis=0, mode="nearest")
    return Rotation.from_rotvec(rv).as_matrix()


def smooth_1d(x, good, sigma):
    from scipy.ndimage import gaussian_filter1d
    y = U.fill_gaps(x, good, max_gap=10 ** 9)
    return gaussian_filter1d(y, sigma, axis=0, mode="nearest")


def median_center(x, good):
    out = x - np.median(x[good], axis=0)
    out[~good] = 0.0
    return out


# ------------------------------------------------------------------------------------------- per video
def pass1(job):
    vid, v4_dir, tmp_dir, sample_n, is_train, idx_map, bs_names, out_front, out_norm = job
    from normalize_face_keypoints_v2 import normalize
    p = os.path.join(v4_dir, vid + ".npy")
    if not os.path.exists(p):
        return vid, {"status": "not_extracted"}, None
    rel = np.load(p).astype(np.float64)                              # (T, N, 3)
    origin = np.load(os.path.join(v4_dir, "_origin", vid + ".npy")).astype(np.float64)
    det = np.load(os.path.join(v4_dir, "_detection", vid + ".npy")).astype(bool)
    blend = np.load(os.path.join(v4_dir, "_blendshapes", vid + ".npy")).astype(np.float32)
    mat = np.load(os.path.join(v4_dir, "_matrix", vid + ".npy")).astype(np.float64)
    T = len(rel)
    P = rel + origin[:, None]                                       # absolute pixels
    rig = [idx_map[i] for i in RIGID]
    info = {"status": "ok", "frames": int(T)}
    good = det.copy()
    head_raw = np.full((T, len(RAW_NAMES)), np.nan, dtype=np.float32)
    head = np.zeros((T, len(HEAD_NAMES) - 1), dtype=np.float32)
    frontal = np.zeros((T, 83, 3), dtype=np.float64)
    if good.sum() >= 10:
        A = P[:, rig]
        Q = reference_shape(A, good)
        R, s, t, rms = umeyama(Q, A)
        med_rms = float(np.median(rms[good]))
        good &= rms <= BAD_FIT_FACTOR * max(med_rms, 1e-9)
        info["fit_rms_median"] = round(med_rms, 5)
        info["bad_fit_frames"] = int((det & ~good).sum())
    if good.sum() >= 10:
        Rs = smooth_rotations(R, good, SMOOTH_SIGMA)
        ss = np.exp(smooth_1d(np.log(np.maximum(s, 1e-9)), good, SMOOTH_SIGMA))
        ts = smooth_1d(t, good, SMOOTH_SIGMA)
        yaw, pitch, roll = euler_zyx(Rs)
        iod = np.linalg.norm(P[:, idx_map[263]] - P[:, idx_map[33]], axis=1)
        iod_med = float(np.median(iod[good]))
        feats = np.stack([yaw, pitch, U.wrap_angle(roll), ts[:, 0] / iod_med, ts[:, 1] / iod_med, np.log(ss)], 1)
        feats = median_center(feats, good)
        feats[:, 2] = U.wrap_angle(feats[:, 2])
        head = U.fill_gaps(feats, good, max_gap=25).astype(np.float32)
        # MediaPipe's own pose (cross-check only)
        mp_ok = good & (np.abs(mat).sum(axis=(1, 2)) > 0)
        mp_ang = np.zeros((T, 3))
        if mp_ok.sum() >= 10:
            Rm = mat[:, :3, :3] / np.maximum(np.linalg.norm(mat[:, :3, 0], axis=1), 1e-9)[:, None, None]
            my, mpi, mr = euler_zyx(Rm)
            mp_ang = median_center(np.stack([my, mpi, U.wrap_angle(mr)], 1), mp_ok)
            corr = {}
            for k, (a, b) in {"yaw": (feats[:, 0], mp_ang[:, 0]), "pitch": (feats[:, 1], mp_ang[:, 1]),
                              "roll": (feats[:, 2], mp_ang[:, 2])}.items():
                if np.std(a[mp_ok]) > 0 and np.std(b[mp_ok]) > 0:
                    corr[k] = round(abs(float(np.corrcoef(a[mp_ok], b[mp_ok])[0, 1])), 3)
            info["abs_corr_with_mediapipe"] = corr
        raw = np.concatenate([feats, mp_ang], axis=1).astype(np.float32)
        raw[~good] = np.nan
        head_raw = raw
        # frontalized 83 points: R^T (P - t) / s, then normalized like v2 / v3
        P83 = P[:, :83]
        F = np.einsum("tji,tnj->tni", Rs, P83 - ts[:, None]) / ss[:, None, None]
        F[~good] = 0.0
        frontal = F
        info["median_iod_px"] = round(iod_med, 2)
        info["yaw_sd_deg"] = round(float(np.degrees(np.std(feats[good, 0]))), 2)
        info["pitch_sd_deg"] = round(float(np.degrees(np.std(feats[good, 1]))), 2)
    else:
        info["status"] = "too_few_detections"
    info["detected"] = round(float(good.mean()), 4)
    keep = [i for i, n in enumerate(bs_names) if n != "_neutral"]
    bs = U.fill_gaps(np.where(good[:, None], blend[:, keep], 0.0), good, max_gap=25).astype(np.float32)
    np.save(os.path.join(tmp_dir, f"{vid}_head.npy"), head)
    np.save(os.path.join(tmp_dir, f"{vid}_good.npy"), good)
    np.save(os.path.join(tmp_dir, f"{vid}_bs.npy"), bs.astype(np.float16))
    # face folders (normalization is per video): frontalized, and plain (= v3 procedure)
    info["frontal_written"] = info["normalized_written"] = False
    if good.any():
        out, fdet, _ = normalize(frontal, 1.0, 1.0, roll_align=True, scale_mode="video", detected=good)
        if out is not None:
            U.save_atomic(os.path.join(out_front, vid + ".npy"), out.astype(np.float32))
            np.save(os.path.join(out_front, "_detection", vid + ".npy"), fdet)
            info["frontal_written"] = True
    if det.any():
        out, ndet, _ = normalize(P[:, :83], 1.0, 1.0, roll_align=True, scale_mode="video", detected=det)
        if out is not None:
            U.save_atomic(os.path.join(out_norm, vid + ".npy"), out.astype(np.float32))
            np.save(os.path.join(out_norm, "_detection", vid + ".npy"), ndet)
            info["normalized_written"] = True
    os.makedirs(os.path.join(v4_dir, "_head_raw"), exist_ok=True)
    U.save_atomic(os.path.join(v4_dir, "_head_raw", vid + ".npy"), head_raw)
    sample = (U.sample_rows(head, good, sample_n, seed=zlib.crc32(vid.encode()))
              if is_train and good.any() else None)
    return vid, info, sample


def pass2(job):
    vid, tmp_dir, scales, out_head, out_hb = job
    head = np.load(os.path.join(tmp_dir, f"{vid}_head.npy"))
    good = np.load(os.path.join(tmp_dir, f"{vid}_good.npy"))
    bs = np.load(os.path.join(tmp_dir, f"{vid}_bs.npy")).astype(np.float32)
    h = np.clip(head / scales[None], -CLIP, CLIP)
    h = np.concatenate([h, good[:, None].astype(np.float32)], axis=1)
    U.save_atomic(os.path.join(out_head, vid + ".npy"), h.astype(np.float16))
    U.save_atomic(os.path.join(out_hb, vid + ".npy"), np.concatenate([h, bs], axis=1).astype(np.float16))
    return vid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v4-dir", default=V4_DIR)
    ap.add_argument("--head-dir", default=HEAD_DIR)
    ap.add_argument("--head-blend-dir", default=HEAD_BLEND_DIR)
    ap.add_argument("--frontal-dir", default=FRONTAL_DIR)
    ap.add_argument("--normalized-dir", default=NORM_DIR)
    ap.add_argument("--split-file", default=U.SPLIT_FILE)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--samples-per-video", type=int, default=3000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    outs = (args.head_dir, args.head_blend_dir, args.frontal_dir, args.normalized_dir)
    if all(os.path.exists(os.path.join(d, "_SOURCE.txt")) and not os.path.exists(os.path.join(d, "_INCOMPLETE"))
           for d in outs) and not args.overwrite:
        print("v4 streams are complete already (use --overwrite to rebuild)")
        return 0
    idx_path = os.path.join(args.v4_dir, "_indices.json")
    names_path = os.path.join(args.v4_dir, "_blendshape_names.json")
    if not (os.path.exists(idx_path) and os.path.exists(names_path)):
        print(f"ERROR: {args.v4_dir} has no _indices.json / _blendshape_names.json (run extract_face_v4.py)")
        return 2
    with open(idx_path) as f:
        indices = json.load(f)["indices"]
    idx_map = {raw: i for i, raw in enumerate(indices)}
    missing_rigid = [i for i in RIGID if i not in idx_map]
    if missing_rigid:
        print(f"ERROR: anchor points {missing_rigid} were not saved by the extraction")
        return 2
    with open(names_path) as f:
        bs_names = json.load(f)
    for d in outs:
        U.mark_incomplete(d)
    os.makedirs(os.path.join(args.frontal_dir, "_detection"), exist_ok=True)
    os.makedirs(os.path.join(args.normalized_dir, "_detection"), exist_ok=True)
    tmp_dir = os.path.join(args.head_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    splits = U.split_videos(args.split_file)
    train = set(splits.get("train", []))
    vids = U.all_split_videos(args.split_file)
    jobs = [(v, args.v4_dir, tmp_dir, args.samples_per_video, v in train, idx_map, bs_names,
             args.frontal_dir, args.normalized_dir) for v in vids]
    report, samples = {}, []
    with mproc.get_context("spawn").Pool(args.workers) as pool:
        for i, (vid, info, sample) in enumerate(pool.imap_unordered(pass1, jobs), 1):
            report[vid] = info
            if sample is not None and len(sample):
                samples.append(sample)
            if i % 50 == 0 or i == len(jobs):
                print(f"  pass 1: {i}/{len(jobs)}", flush=True)
    if not samples:
        print("ERROR: no usable training video (extraction missing?)")
        return 2
    scales = U.robust_scale(np.concatenate(samples, axis=0))
    ok = [v for v in vids if report[v]["status"] in ("ok", "too_few_detections")]
    with mproc.get_context("spawn").Pool(args.workers) as pool:
        jobs2 = [(v, tmp_dir, scales, args.head_dir, args.head_blend_dir) for v in ok]
        for i, _ in enumerate(pool.imap_unordered(pass2, jobs2), 1):
            if i % 100 == 0 or i == len(ok):
                print(f"  pass 2: {i}/{len(ok)}", flush=True)
    n_front = sum(1 for v in ok if report[v].get("frontal_written"))
    n_norm = sum(1 for v in ok if report[v].get("normalized_written"))
    head_names = HEAD_NAMES
    bs_keep = [f"bs_{n}" for n in bs_names if n != "_neutral"]
    U.write_json(os.path.join(args.head_dir, "_names.json"), head_names)
    U.write_json(os.path.join(args.head_blend_dir, "_names.json"), head_names + bs_keep)
    for d in (args.head_dir, args.head_blend_dir):
        U.write_json(os.path.join(d, "_scales.json"),
                     {"channels": head_names[:-1], "scales": [float(x) for x in scales], "clip": CLIP,
                      "fitted_on": "train split good frames", "blendshapes": "raw scores, not scaled"})
    U.write_json(os.path.join(args.v4_dir, "_head_raw_names.json"), RAW_NAMES)
    U.write_json(os.path.join(args.head_dir, "_report.json"), report)
    for d in outs:
        with open(os.path.join(d, "_SOURCE.txt"), "w") as f:
            f.write(f"make_v4_streams.py from {args.v4_dir}\n")
        U.mark_complete(d)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    corr = [r.get("abs_corr_with_mediapipe", {}) for r in report.values()]
    summ = {k: round(float(np.median([c[k] for c in corr if k in c])), 3) for k in ("yaw", "pitch", "roll")
            if any(k in c for c in corr)}
    not_ok = {v: r["status"] for v, r in report.items() if r["status"] != "ok"}
    print(f"wrote {len(ok)} head / head+blend files, {n_front} frontalized and {n_norm} normalized face files")
    print(f"median |corr| of the fitted angles with MediaPipe's matrix angles: {summ}")
    if not_ok:
        print(f"{len(not_ok)} videos not ok, e.g. {list(not_ok.items())[:5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
