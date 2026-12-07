"""
signal_check.py -- is there head-movement / blink information at phrase starts that the model misses?
(claude/encoder_ideas.md, check 3.2; needs the v4 re-extraction: extract_face_v4.py + make_v4_streams.py)

Anchors (gold labels; window +-10 frames = +-0.2 s around the anchor frame, 50 fps):
  phrase starts            by what precedes them: continuous (no Outside gap), short pause (1-12 Outside
                           frames), long pause (> 12)
  within-phrase pauses     onsets of signs INSIDE a gold phrase (gloss labels processed_data/BIO_tags) that
                           follow the previous sign after a 1-12 frame gap (and, separately, with no gap):
                           the places where a pause does NOT start a phrase
  found / missed (test)    gold phrase starts found by every seed / by no seed of the reference model
                           (default R = 700-702, the proposed model trained on vine-B660; the pipeline falls
                           back to X = 791-793; peak picking + threshold tuned on each run's validation
                           predictions, +-5 frames), as in characterize_missed_starts.py
Measures in the window (v4 head pose from the rigid fit, MediaPipe blendshapes):
  head event     the head's angular speed (yaw, pitch, roll; smoothed, sigma 2 frames) exceeds the video's
                 90th percentile somewhere in the window                                  -> rate
  head speed     maximum angular speed in the window / the video's median angular speed  -> AUC
  nod / turn     the same for |pitch velocity| / |yaw velocity|                            -> AUC
  blink          a blink (eyeBlink mean above a per-video threshold for 2-20 frames) overlaps the window -> rate
  brow change    range of browInnerUp in the window / the video's median absolute deviation -> AUC
Comparisons (bootstrap over videos, 95% CI): rate differences, and AUC = P(value at A > value at B)
(.5 = no difference).
  TRAIN (model-free, 529 videos): phrase start after a short pause vs within-phrase short pause;
                                  all phrase starts vs all within-phrase sign onsets
  TEST  (reference model R):      missed vs found starts; missed vs within-phrase short pauses
If missed starts after short pauses often carry a head movement or a blink that within-phrase pauses do
not, a head / blink encoder has something to learn (and this is an RQ2 result in its own right).

Output: evaluation_phrase/signal_check/signal_summary.txt, signal_anchors.csv (one row per anchor)

    python signal_check.py
    python signal_check.py --runs multistream_bilstm-791 multistream_bilstm-792 multistream_bilstm-793 --n-boot 1000
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "data_processing"))

from count_oracle_decoding import peaks_with_heights, tune_peaks_on_val  # noqa: E402
from phrase_stats import PRED_ROOT, load_predictions  # noqa: E402
from src.metrics import B_TAG, O_TAG, classify_gold_boundaries, match_boundaries  # noqa: E402
import stream_build_utils as U  # noqa: E402

FPS = 50.0
WIN = 10
TOL = 5
SHORT = 12
V4 = "processed_data/face_v4"
PHRASE_LABELS = "processed_data/BIO_tags_phrase_v2"
SIGN_LABELS = "processed_data/BIO_tags"
DEFAULT_RUNS = ["multistream_bilstm-700", "multistream_bilstm-701", "multistream_bilstm-702"]
CONT_FEATS = ["head_speed", "nod", "turn", "brow_change"]
BIN_FEATS = ["head_event", "blink"]


# ------------------------------------------------------------------------------------------- signals
def segments(bio):
    """[(start, end_inclusive)] from a BIO array (B starts, O ends; I after O starts too)."""
    segs, start = [], -1
    for i, t in enumerate(bio):
        if t == 2:
            if start != -1:
                segs.append((start, i - 1))
            start = i
        elif t == O_TAG:
            if start != -1:
                segs.append((start, i - 1))
                start = -1
        elif start == -1:
            start = i
    if start != -1:
        segs.append((start, len(bio) - 1))
    return segs


def video_signals(vid, bs_names):
    hp = os.path.join(V4, "_head_raw", vid + ".npy")
    bp = os.path.join(V4, "_blendshapes", vid + ".npy")
    if not (os.path.exists(hp) and os.path.exists(bp)):
        return None
    raw = np.load(hp).astype(np.float64)
    det = ~np.isnan(raw[:, 0])
    if det.sum() < 50:
        return None
    ang = U.fill_gaps(np.nan_to_num(raw[:, :3]), det, max_gap=10 ** 9)
    ang = gaussian_filter1d(ang, 2.0, axis=0, mode="nearest")
    vel = np.degrees(np.gradient(ang, axis=0)) * FPS                     # deg / s
    # frames next to an undetected frame are unreliable
    near_bad = np.convolve((~det).astype(float), np.ones(5), mode="same") > 0
    ok = det & ~near_bad
    omega = np.linalg.norm(vel, axis=1)
    sig = {"T": len(raw), "ok": ok,
           "omega": np.where(ok, omega, np.nan), "nod": np.where(ok, np.abs(vel[:, 1]), np.nan),
           "turn": np.where(ok, np.abs(vel[:, 0]), np.nan)}
    for k in ("omega", "nod", "turn"):
        v = sig[k][ok]
        sig[k + "_med"] = float(np.median(v)) if len(v) else np.nan
    sig["omega_p90"] = float(np.percentile(sig["omega"][ok], 90)) if ok.any() else np.nan
    b = np.load(bp).astype(np.float64)
    name = {n: i for i, n in enumerate(bs_names)}
    blink = (b[:, name["eyeBlinkLeft"]] + b[:, name["eyeBlinkRight"]]) / 2 if "eyeBlinkLeft" in name else None
    brow = b[:, name["browInnerUp"]] if "browInnerUp" in name else None
    Tb = min(len(b), len(det))
    if blink is not None:
        bl = blink[:Tb]
        good = det[:Tb]
        med = np.median(bl[good])
        thr = max(0.35, med + 0.5 * (np.percentile(bl[good], 99) - med))
        high = (bl > thr) & good
        mask = np.zeros(len(det), bool)
        start = None
        for i in range(Tb + 1):
            h = high[i] if i < Tb else False
            if h and start is None:
                start = i
            elif not h and start is not None:
                if 2 <= i - start <= 20:
                    mask[start:i] = True
                start = None
        sig["blink"] = mask
        sig["blink_ok"] = np.r_[good, np.zeros(len(det) - Tb, bool)]
    if brow is not None:
        br = np.full(len(det), np.nan)
        br[:Tb] = np.where(det[:Tb], brow[:Tb], np.nan)
        v = br[~np.isnan(br)]
        sig["brow"] = br
        sig["brow_mad"] = float(np.median(np.abs(v - np.median(v)))) if len(v) else np.nan
    return sig


def window_features(sig, t):
    a, b = max(0, t - WIN), min(sig["T"], t + WIN + 1)
    if a >= b or sig["ok"][a:b].mean() < 0.5:
        return None
    f = {}
    om = sig["omega"][a:b]
    f["head_speed"] = float(np.nanmax(om) / sig["omega_med"]) if sig["omega_med"] > 0 else np.nan
    f["head_event"] = float(np.nanmax(om) > sig["omega_p90"])
    f["nod"] = float(np.nanmax(sig["nod"][a:b]) / sig["nod_med"]) if sig["nod_med"] > 0 else np.nan
    f["turn"] = float(np.nanmax(sig["turn"][a:b]) / sig["turn_med"]) if sig["turn_med"] > 0 else np.nan
    if "blink" in sig:
        f["blink"] = float(sig["blink"][a:b].any()) if sig["blink_ok"][a:b].mean() >= 0.5 else np.nan
    else:
        f["blink"] = np.nan
    if "brow" in sig and sig["brow_mad"] > 0:
        w = sig["brow"][a:b]
        w = w[~np.isnan(w)]
        f["brow_change"] = float((w.max() - w.min()) / sig["brow_mad"]) if len(w) >= 3 else np.nan
    else:
        f["brow_change"] = np.nan
    return f


def anchors_of(vid):
    """[(frame, kind)] for one video from the gold phrase and sign labels."""
    pp = os.path.join(PHRASE_LABELS, vid + ".npy")
    if not os.path.exists(pp):
        return []
    phrase = np.load(pp).astype(np.int64)
    out = []
    for s, typ, gap in classify_gold_boundaries(phrase, SHORT):
        if typ != "video_start":
            out.append((s, f"start:{typ}"))
    sp = os.path.join(SIGN_LABELS, vid + ".npy")
    if os.path.exists(sp):
        sign = np.load(sp).astype(np.int64)
        T = min(len(sign), len(phrase))
        starts = {s for s, _, _ in classify_gold_boundaries(phrase, SHORT)}
        segs = [(a, b) for a, b in segments(sign[:T])]
        for (a0, e0), (b1, _) in zip(segs[:-1], segs[1:]):
            gap = b1 - e0 - 1
            if b1 in starts or b1 >= T:
                continue
            if np.all(phrase[e0:b1 + 1] != O_TAG):                    # the whole transition is inside a phrase
                if gap == 0:
                    out.append((b1, "within:continuous"))
                elif gap <= SHORT:
                    out.append((b1, "within:short_pause"))
    return out


def found_missed(runs, vids):
    """{(vid, frame): n seeds that found the start} on test, tuned peak decoder per run."""
    hits = {}
    for r in runs:
        tuned = tune_peaks_on_val(load_predictions(PRED_ROOT, r, "val"))
        probs, _, gold = load_predictions(PRED_ROOT, r, "test")
        for v in vids:
            if v not in probs:
                continue
            idx, h = peaks_with_heights(probs[v][B_TAG], tuned["min_dist"], tuned["sigma"])
            pred = np.sort(idx[h >= tuned["thr"]])
            cls = classify_gold_boundaries(gold[v], SHORT)
            gs = np.array([s for s, _, _ in cls], dtype=np.int64)
            ok, _, _ = match_boundaries(gs, pred, TOL)
            for s, o in zip(gs, ok):
                hits[(v, int(s))] = hits.get((v, int(s)), 0) + int(o)
    return hits


# ------------------------------------------------------------------------------------------- statistics
def auc(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    r = rankdata(np.r_[a, b])
    return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def boot_compare(rows, ga, gb, feat, kind, n_boot, seed=0, max_per_group=40000):
    """rows: list of dicts with 'video', 'group', features. Cluster bootstrap over videos."""
    rng = np.random.default_rng(seed)
    A = [r for r in rows if r["group"] == ga and not np.isnan(r[feat])]
    B = [r for r in rows if r["group"] == gb and not np.isnan(r[feat])]
    if len(A) < 5 or len(B) < 5:
        return None
    for lst in (A, B):
        if len(lst) > max_per_group:
            keep = rng.choice(len(lst), max_per_group, replace=False)
            lst[:] = [lst[i] for i in keep]
    vids = sorted({r["video"] for r in A + B})
    vpos = {v: i for i, v in enumerate(vids)}
    va = np.array([vpos[r["video"]] for r in A])
    vb = np.array([vpos[r["video"]] for r in B])
    xa = np.array([r[feat] for r in A])
    xb = np.array([r[feat] for r in B])

    def stat(wa, wb):
        if kind == "rate":
            return np.average(xa, weights=wa) - np.average(xb, weights=wb)
        ra, rb = np.repeat(xa, wa.astype(int)), np.repeat(xb, wb.astype(int))
        return auc(ra, rb)

    point = stat(np.ones(len(xa)), np.ones(len(xb)))
    draws = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(vids), len(vids)), minlength=len(vids)).astype(float)
        wa, wb = cnt[va], cnt[vb]
        if wa.sum() == 0 or wb.sum() == 0:
            continue
        draws.append(stat(wa, wb))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi, len(A), len(B), float(np.mean(xa)), float(np.mean(xb))


def sg(x):
    s = f"{x:+.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def nm(x):
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.2f}"


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS, help="reference runs for found / missed (test)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out-dir", default=os.path.join("evaluation_phrase", "signal_check"))
    ap.add_argument("--max-train-videos", type=int, default=0, help="0 = all training videos")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    names_path = os.path.join(V4, "_blendshape_names.json")
    if not os.path.exists(os.path.join(V4, "_head_raw_names.json")) or not os.path.exists(names_path):
        print("ERROR: run data_processing/extract_face_v4.py and make_v4_streams.py first")
        return 2
    with open(names_path) as f:
        bs_names = json.load(f)
    splits = U.split_videos()
    rows = []
    train = splits["train"][:args.max_train_videos] if args.max_train_videos else splits["train"]
    n_sig = 0
    for split, vids in (("train", train), ("test", splits["test"])):
        hits = {}
        if split == "test":
            try:
                hits = found_missed(args.runs, vids)
            except (FileNotFoundError, RuntimeError) as e:
                print(f"note: no found / missed split ({e})")
        for v in vids:
            sig = video_signals(v, bs_names)
            if sig is None:
                continue
            n_sig += 1
            for t, kind in anchors_of(v):
                f = window_features(sig, t)
                if f is None:
                    continue
                row = {"split": split, "video": v, "frame": t, "group": kind, **f}
                if split == "test" and kind.startswith("start:") and (v, t) in hits:
                    n = hits[(v, t)]
                    row["seeds_found"] = n
                    if n == 0 or n == len(args.runs):
                        rows.append({**row, "group": "missed" if n == 0 else "found"})
                        if kind == "start:short_pause":
                            rows.append({**row, "group": "missed:short_pause" if n == 0 else "found:short_pause"})
                rows.append(row)
    if not rows:
        print("No anchors (labels or v4 files missing).")
        return 2
    lines = [f"SIGNAL CHECK: head movement and blinks within +-{WIN} frames (+-{WIN / FPS:.1f} s) of anchors",
             f"{n_sig} videos with v4 signals; gold phrase labels {PHRASE_LABELS}, gloss labels {SIGN_LABELS}.", ""]
    for split in ("train", "test"):
        R = [r for r in rows if r["split"] == split]
        groups = sorted({r["group"] for r in R})
        lines.append(f"{split.upper()}: anchors per group")
        lines.append(f"  {'group':<26} {'n':>7} " + " ".join(f"{f:>11}" for f in BIN_FEATS)
                     + " " + " ".join(f"{'med ' + f:>16}" for f in CONT_FEATS))
        for g in groups:
            G = [r for r in R if r["group"] == g]
            rates = [np.nanmean([r[f] for r in G]) for f in BIN_FEATS]
            meds = [np.nanmedian([r[f] for r in G]) for f in CONT_FEATS]
            lines.append(f"  {g:<26} {len(G):>7} " + " ".join(f"{nm(x):>11}" for x in rates)
                         + " " + " ".join(f"{nm(x):>16}" for x in meds))
        lines.append("")
        if split == "train":
            pairs = [("start:short_pause", "within:short_pause"), ("start:continuous", "within:continuous"),
                     ("start:long_pause", "within:short_pause")]
        else:
            pairs = [("missed", "found"), ("missed:short_pause", "found:short_pause"),
                     ("missed:short_pause", "within:short_pause"), ("start:short_pause", "within:short_pause")]
        for ga, gb in pairs:
            res = []
            for f in BIN_FEATS:
                r = boot_compare(R, ga, gb, f, "rate", args.n_boot)
                if r:
                    res.append(f"{f} rate {nm(r[5])} vs {nm(r[6])}, difference {sg(r[0])} (95% CI: {sg(r[1])} to {sg(r[2])})")
            for f in CONT_FEATS:
                r = boot_compare(R, ga, gb, f, "auc", args.n_boot)
                if r:
                    res.append(f"{f} AUC {nm(r[0])} (95% CI: {nm(r[1])} to {nm(r[2])})")
            if res:
                lines.append(f"  {ga} vs {gb}:")
                lines += [f"      {x}" for x in res]
        lines.append("")
    lines.append("AUC = P(value at the first group > value at the second); .5 = no difference. Bootstrap over videos.")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out_dir, "signal_summary.txt"), "w") as f:
        f.write(text + "\n")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(args.out_dir, "signal_anchors.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
