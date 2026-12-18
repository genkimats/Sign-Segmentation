"""
paired_main_metrics.py -- paired-bootstrap 95% CIs (over test videos, seeds averaged) for the differences
A - B in the main-result measures that compare_new_arms.py does not give CIs for:

  precision and recall of phrase starts (+-5 frames, counts pooled over videos, as in the main table),
  boundary F1 (same, as a check against compare_new_arms.py),
  IoU (per-video mean),
  |% - 1|: distance of the per-video-averaged Percentage of Segments from 1 (the ideal),
  plus, for reference, the mean over videos of |% - 1| per video.

Decoder: peak picking + threshold, tuned on validation per run (same as decoder_ablation.py, o_min = 5).
Each bootstrap draw resamples the videos once, shared by both arms; within an arm the statistic is computed
per run on the drawn videos and averaged over runs.

    python paired_main_metrics.py --a multistream_bilstm-491 multistream_bilstm-492 multistream_bilstm-493 \
        --b bilstm_2023-349 bilstm_2023-350 bilstm_2023-351 --labels Proposed Moryossef256 \
        --out-dir evaluation_phrase/paired_main_metrics/final256
    python paired_main_metrics.py --selftest
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from count_oracle_decoding import starts_to_segments, tune_peaks_on_val  # noqa: E402
from decoder_ablation import score, thr_peaks  # noqa: E402
from phrase_stats import PRED_ROOT, load_predictions  # noqa: E402
from src.metrics import B_TAG  # noqa: E402


def per_video(run, split, pred_root, o_min=5):
    val = load_predictions(pred_root, run, "val")
    probs, _, gold = load_predictions(pred_root, run, split)
    tpk = tune_peaks_on_val(val)
    segs = {v: starts_to_segments(thr_peaks(p[B_TAG], tpk), p, o_min) for v, p in probs.items()}
    _, pv = score(segs, gold)
    return pv


def arm_stats(pvs, vids):
    """pvs: per-video dicts of each run; vids: list of videos (with repeats) -> dict of statistics."""
    out = {k: [] for k in ("precision", "recall", "bf1", "iou", "pct_dist", "mean_abs_pct_dist")}
    for pv in pvs:
        tp = sum(pv[v]["bnd5"][0] for v in vids)
        npred = sum(pv[v]["bnd5"][1] for v in vids)
        ngold = sum(pv[v]["bnd5"][2] for v in vids)
        p = tp / npred if npred else 0.0
        r = tp / ngold if ngold else 0.0
        out["precision"].append(p)
        out["recall"].append(r)
        out["bf1"].append(2 * p * r / (p + r) if p + r else 0.0)
        out["iou"].append(np.mean([pv[v]["iou"] for v in vids]))
        pc = np.array([pv[v]["pct"] for v in vids], dtype=float)
        out["pct_dist"].append(abs(np.nanmean(pc) - 1.0))
        out["mean_abs_pct_dist"].append(np.nanmean(np.abs(pc - 1.0)))
    return {k: float(np.mean(v)) for k, v in out.items()}


NAMES = [("precision", "precision of starts (+-0.1 s, pooled)"), ("recall", "recall of starts (+-0.1 s, pooled)"),
         ("bf1", "boundary F1 (+-0.1 s; check)"), ("iou", "IoU (per-video mean)"),
         ("pct_dist", "|% - 1| (per-video-averaged %)"), ("mean_abs_pct_dist", "mean over videos of |% - 1| (reference)")]


def compare(runs_a, runs_b, split, pred_root, n_boot=10000, seed=0):
    pa = [per_video(r, split, pred_root) for r in runs_a]
    pb = [per_video(r, split, pred_root) for r in runs_b]
    vids = sorted(set.intersection(*[set(p) for p in pa + pb]))
    A, B = arm_stats(pa, vids), arm_stats(pb, vids)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k, _ in NAMES}
    for _ in range(n_boot):
        idx = [vids[i] for i in rng.integers(0, len(vids), len(vids))]
        a, b = arm_stats(pa, idx), arm_stats(pb, idx)
        for k, _ in NAMES:
            draws[k].append(a[k] - b[k])
    res = {k: (A[k], B[k], A[k] - B[k], float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5)))
           for k, _ in NAMES}
    return res, len(vids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", nargs="+")
    ap.add_argument("--b", nargs="+")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--pred-root", default=PRED_ROOT)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-dir", default=os.path.join("evaluation_phrase", "paired_main_metrics"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 0 if selftest() else 1
    res, nv = compare(a.a, a.b, a.split, a.pred_root, a.n_boot)
    la, lb = a.labels
    L = [f"Paired main-result measures ({a.split}, {nv} videos); A = {la}: {' '.join(a.a)}; B = {lb}: {' '.join(a.b)}",
         "Decoder: peak picking + threshold tuned on val per run (o_min = 5). Seeds averaged within each arm.",
         f"95% CI: paired bootstrap over videos, {a.n_boot} draws.", "",
         f"{'measure':<46}{la:>12}{lb:>14}   A - B (95% CI)"]
    for k, name in NAMES:
        va, vb, d, lo, hi = res[k]
        L.append(f"{name:<46}{va:>12.3f}{vb:>14.3f}   {d:+.3f} (95% CI: {lo:+.3f} to {hi:+.3f})")
    txt = "\n".join(L) + "\n"
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "summary.txt"), "w") as f:
        f.write(txt)
    print(txt)
    return 0


def selftest():
    import json
    import tempfile
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f"{d}/labels")
        golds = {}
        for i in range(6):
            g = np.zeros(2000, dtype=np.int64)
            t = 40
            while t < 1900:
                L = int(rng.integers(50, 150))
                g[t], g[t + 1:t + L] = 2, 1
                t += L + int(rng.integers(10, 40))
            golds[f"v{i}"] = g
            np.save(f"{d}/labels/v{i}.npy", g)
        for run, noise in (("good-1", 0.0), ("bad-1", 0.5)):
            os.makedirs(f"{d}/pred/{run}")
            for split in ("val", "test"):
                arrs = {}
                for v, g in golds.items():
                    q = np.full((3, len(g)), 0.05, dtype=np.float32)
                    q[0, g == 0], q[1, g != 0] = 0.9, 0.9
                    for s in np.where(g == 2)[0]:
                        if rng.uniform() < noise:
                            continue                       # the bad model misses half the starts
                        for j, hgt in zip(range(s, s + 5), (0.4, 0.6, 0.8, 0.6, 0.4)):
                            q[2, j] = hgt
                    arrs[v] = (q / q.sum(0, keepdims=True)).astype(np.float16)
                np.savez_compressed(f"{d}/pred/{run}/{split}.npz", **arrs)
                with open(f"{d}/pred/{run}/{split}_meta.json", "w") as f:
                    json.dump({"run": run, "labels_dir": f"{d}/labels", "description": run}, f)
        res, nv = compare(["good-1"], ["bad-1"], "test", f"{d}/pred", n_boot=200)
    ok = [("good model: recall about 1", res["recall"][0] > 0.95),
          ("bad model misses about half: recall difference > .3, CI above 0", res["recall"][2] > 0.3 and res["recall"][3] > 0),
          ("F1 check consistent with P and R", abs(res["bf1"][0] - 2 * res["precision"][0] * res["recall"][0]
                                                    / (res["precision"][0] + res["recall"][0])) < 1e-9),
          ("bad model predicts too few segments: |% - 1| larger", res["pct_dist"][2] < 0)]
    for name, c in ok:
        print(f"  [{'ok' if c else 'FAIL'}] {name}")
    return all(c for _, c in ok)


if __name__ == "__main__":
    sys.exit(main())
