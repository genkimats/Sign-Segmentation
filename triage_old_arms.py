"""
triage_old_arms.py -- screen the old "promising" arms with the tuned decoder (no training).

Every arm here was trained on the OLD split, whose training set contained one validation video
(1244581_B). So: VALIDATION ONLY, that video left out (13 videos), and the result is a screen, not a
claim -- validation is also what the thesis uses for model selection.

Per run (saved validation predictions, evaluate_phrase.py --split val --save-predictions):
  Frame F1         argmax, macro over O / I / B, frames of the 13 videos pooled
  bF1 tuned        boundary F1 within +-5 frames (+-0.1 s), peak picking + threshold tuned on the SAME 13
                   videos (count_oracle_decoding grid) -- optimistic, as on the validation slides
  bF1 LOVO         the same decoder, but each video is decoded with the setting tuned on the OTHER 12
                   videos (leave-one-video-out): an honest validation number, used for the screen
  P / R            precision / recall of the LOVO starts
Per arm: mean over its runs. Difference arm minus the pooled reference runs (373-375, 124-126, 115-117,
347): paired bootstrap over the 13 videos (runs averaged within each arm), 95% CI; P(diff <= 0).
Flag "retrain?" when the LOVO bF1 difference is >= +.010 and P(diff <= 0) <= .20 (single-seed arms are
only hints either way).

Output: evaluation_phrase/triage/triage_summary.txt, triage_runs.csv

    python triage_old_arms.py
    python triage_old_arms.py --exclude 1244581_B --n-boot 5000
"""
import argparse
import csv
import os
import sys

import numpy as np

from count_oracle_decoding import MIN_DIST_GRID, SIGMA_GRID, THR_GRID, peaks_with_heights
from frame_f1_stats import bnd_f1, confusion, macro_f1
from phrase_stats import PRED_ROOT, boundary_counts, gold_starts_of, load_predictions
from src.metrics import B_TAG

M = "multistream_bilstm"
ARMS = [  # (label, prefixes, trained on)
    ("BlockGCN stream encoders (271-273)", [271, 272, 273], "vine"),
    ("stream dropout 0.2 (190-192)", [190, 191, 192], "z790"),
    ("TE-hand-linear (405-407)", [405, 406, 407], "vine"),
    ("TE-face-multirate, v2 face (408-410)", [408, 409, 410], "z790"),
    ("TE-face-regions control, v2 face (411-413)", [411, 412, 413], "z790"),
    ("compact face + irises, full-frame face (229-231)", [229, 230, 231], "vine"),
    ("BS-split body stream (414, 1 seed)", [414], "vine"),
    ("FS-mouth-eyes face subset (418, 1 seed)", [418], "z790"),
    ("MLP branches + fusion (420, 1 seed)", [420], "z790"),
    ("SH4 sign head + cascade (358, 1 seed)", [358], "vine"),
    ("SH5 sign head + cascade, detached (359, 1 seed)", [359], "vine"),
    ("SH8 sign head + sign-category head (362, 1 seed)", [362], "z790"),
]
REFERENCES = [
    ("LC 100%, B+H+Fc (373-375)", [373, 374, 375], "z790, z790, vine"),
    ("B+H+Fc (124-126)", [124, 125, 126], "vine"),
    ("B+H+Fc (115-117)", [115, 116, 117], "z790"),
    ("TC0 reference B+H+Fc (347)", [347], "vine"),
]
TOL = 5
PARAMS = [(md, sg, thr) for md in MIN_DIST_GRID for sg in SIGMA_GRID for thr in THR_GRID]   # tune_peaks_on_val order


def run_metrics(run, exclude):
    """Per-video counts of one run on the validation videos (minus `exclude`)."""
    probs, _, gold = load_predictions(PRED_ROOT, run, "val")
    vids = sorted(v for v in probs if v not in exclude)
    conf = np.stack([confusion(gold[v], probs[v].argmax(axis=0)) for v in vids])           # (V, 3, 3)
    gstarts = {v: gold_starts_of(gold[v]) for v in vids}
    C = np.zeros((len(PARAMS), len(vids), 3))                                               # (P, V, 3)
    k = 0
    for md in MIN_DIST_GRID:
        for sg in SIGMA_GRID:
            pk = {v: peaks_with_heights(probs[v][B_TAG], md, sg) for v in vids}
            for thr in THR_GRID:
                for j, v in enumerate(vids):
                    idx, h = pk[v]
                    C[k, j] = boundary_counts(gstarts[v], np.sort(idx[h >= thr]), TOL)
                k += 1
    pooled = bnd_f1(C.sum(axis=1))                                                          # (P,)
    best = int(np.argmax(pooled))                                                           # first maximum
    lovo = np.zeros((len(vids), 3))
    lovo_params = []
    for j in range(len(vids)):
        rest = bnd_f1(C.sum(axis=1) - C[:, j])
        b = int(np.argmax(rest))
        lovo[j] = C[b, j]
        lovo_params.append(PARAMS[b])
    return {"vids": vids, "conf": conf, "tuned_counts": C[best], "lovo_counts": lovo,
            "tuned_params": PARAMS[best], "lovo_params": lovo_params}


def summarize(m):
    tp, npred, ngold = m["lovo_counts"].sum(axis=0)
    return {"frame_f1": float(macro_f1(m["conf"].sum(axis=0))),
            "bnd_tuned": float(bnd_f1(m["tuned_counts"].sum(axis=0))),
            "bnd_lovo": float(bnd_f1(m["lovo_counts"].sum(axis=0))),
            "p_lovo": tp / npred if npred else 0.0, "r_lovo": tp / ngold if ngold else 0.0}


def boot(CA, CB, score, n_boot=5000, seed=0):
    """Paired bootstrap over videos (as frame_f1_stats.bootstrap_diff, seeds fixed): CA / CB (runs, videos, ...).
    Returns (difference, CI low, CI high, share of draws <= 0)."""
    rng = np.random.default_rng(seed)
    nv = CA.shape[1]

    def sc(C, w):
        return score(np.tensordot(w, C, axes=([0], [1]))).mean()

    w0 = np.ones(nv)
    point = sc(CA, w0) - sc(CB, w0)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, nv, nv), minlength=nv).astype(np.float64)
        draws[b] = sc(CA, w) - sc(CB, w)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi), float(np.mean(draws <= 0))


def sgn(x):
    s = f"{x:+.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def fmt(d, lo, hi, *_):
    return f"{sgn(d)} (95% CI: {sgn(lo)} to {sgn(hi)})"


def num(x):
    return f"{x:.3f}".replace("0.", ".", 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude", nargs="*", default=["1244581_B"], help="validation videos left out")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out-dir", default=os.path.join("evaluation_phrase", "triage"))
    args = ap.parse_args()
    exclude = set(args.exclude)
    os.makedirs(args.out_dir, exist_ok=True)

    groups, missing = {}, []
    for label, prefixes, host in REFERENCES + ARMS:
        runs = {}
        for p in prefixes:
            run = f"{M}-{p}"
            try:
                runs[run] = run_metrics(run, exclude)
            except (FileNotFoundError, RuntimeError, KeyError) as e:
                missing.append(f"{run}: {e}")
        groups[label] = (runs, host)

    # common video set (every run should have the same 13)
    all_runs = [m for runs, _ in groups.values() for m in runs.values()]
    if not all_runs:
        print("No predictions found. Run first:\n  python evaluate_phrase.py --model multistream_bilstm --prefixes "
              + " ".join(str(p) for _, ps, _ in REFERENCES + ARMS for p in ps) + " --split val --save-predictions")
        return 2
    vids = sorted(set.intersection(*[set(m["vids"]) for m in all_runs]))

    def arr(runs, key):
        out = []
        for m in runs.values():
            pos = {v: i for i, v in enumerate(m["vids"])}
            out.append(np.stack([m[key][pos[v]] for v in vids]))
        return np.stack(out)

    ref_runs = {r: m for label, _, _ in REFERENCES for r, m in groups[label][0].items()}
    rows, lines = [], []
    lines.append("TRIAGE OF OLD ARMS -- validation only, screening (old split: its training set held 1244581_B)")
    lines.append(f"{len(vids)} validation videos (left out: {', '.join(sorted(exclude)) or 'none'}); "
                 f"boundary F1 = phrase starts within +-{TOL} frames (+-0.1 s); peak picking + threshold.")
    lines.append("bF1 tuned = decoder tuned and scored on the same videos (optimistic); bF1 LOVO = tuned on the other "
                 "videos (honest); Frame F1 = argmax, macro O/I/B.")
    lines.append("")
    hdr = f"{'arm':<52} {'runs':>4} {'Frame F1':>9} {'bF1 tuned':>10} {'bF1 LOVO':>9} {'P':>6} {'R':>6}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    stats = {}
    for label, _, host in REFERENCES + [(None, None, None)] + ARMS:
        if label is None:
            lines.append("")
            continue
        runs = groups[label][0]
        if not runs:
            lines.append(f"{label:<52} {'0':>4}   (no predictions)")
            continue
        s = [summarize(m) for m in runs.values()]
        mean = {k: float(np.mean([x[k] for x in s])) for k in s[0]}
        stats[label] = mean
        lines.append(f"{label:<52} {len(runs):>4} {num(mean['frame_f1']):>9} {num(mean['bnd_tuned']):>10} "
                     f"{num(mean['bnd_lovo']):>9} {num(mean['p_lovo']):>6} {num(mean['r_lovo']):>6}")
        for run, x in zip(runs, s):
            rows.append({"group": label, "trained_on": host, "run": run, **{k: round(v, 4) for k, v in x.items()},
                         "tuned_params": runs[run]["tuned_params"]})

    lines.append("")
    lines.append("DIFFERENCE arm minus the pooled reference runs (" + ", ".join(ref_runs) + "), paired bootstrap over "
                 f"the {len(vids)} videos, {args.n_boot} draws:")
    if ref_runs:
        CB_b, CB_f = arr(ref_runs, "lovo_counts"), arr(ref_runs, "conf")
        for label, _, _ in ARMS:
            runs = groups[label][0]
            if not runs:
                continue
            d_b = boot(arr(runs, "lovo_counts"), CB_b, bnd_f1, n_boot=args.n_boot)
            d_f = boot(arr(runs, "conf"), CB_f, macro_f1, n_boot=args.n_boot)
            p_le0 = d_b[3]
            flag = "retrain?" if d_b[0] >= 0.010 and p_le0 <= 0.20 else ""
            lines.append(f"  {label:<52} bF1 LOVO {fmt(*d_b)}  P(diff<=0) {p_le0:.2f}  | Frame F1 {fmt(*d_f)}  {flag}")
            for r in rows:
                if r["group"] == label:
                    r.update({"diff_bnd_lovo_vs_refs": round(d_b[0], 4), "ci_lo": round(d_b[1], 4),
                              "ci_hi": round(d_b[2], 4), "p_le0": round(p_le0, 3), "flag": flag})
    if missing:
        lines.append("")
        lines.append("MISSING (no saved validation predictions, or the run is not on this machine):")
        lines += [f"  {m}" for m in missing]
    lines.append("")
    lines.append("Read: an arm is only worth retraining on the final split if it beats the references on LOVO bF1 with "
                 "a CI mostly above 0; the old threshold-0.5 gains (lower precision, higher recall) were calibration.")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out_dir, "triage_summary.txt"), "w") as f:
        f.write(text + "\n")
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(args.out_dir, "triage_runs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
