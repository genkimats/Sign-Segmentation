"""
compare_new_arms.py -- the new encoder arms of the unattended run (unattended/plan.py) against the proposed
model, with the metrics and intervals of the thesis.

Reads saved predictions (evaluate_phrase.py --save-predictions, val AND test) of every finished run of the
arms in unattended/plan.py (all trained on vine-B660), with
  R   = the proposed recipe trained on vine-B660 on the face re-extracted there (700-702): the reference
  BH  = B+H without the face stream (727-729): R - BH is the face effect on this machine
  X   = the z790 checkpoints 491-493 evaluated on vine's re-extracted face (791-793, no training)

Metrics (frame_f1_stats.py definitions, so the numbers match the slides)
  boundary F1     phrase starts within +-5 frames (+-0.1 s), peak picking + threshold tuned on validation
                  (count_oracle_decoding.tune_peaks_on_val, per run), counts pooled over the videos of a split.
                  On validation the decoder is tuned and scored on the same videos (optimistic; selection only).
  Frame F1        argmax label per frame, macro F1 over O / I / B
  P / R           precision / recall of the tuned starts (test)
  short-pause R   recall of gold starts after a pause of 1-12 frames (the main error type), tuned starts (test)
Every difference (arm minus comparison group): paired bootstrap over test videos, seeds fixed (videos) and
seeds also resampled (videos + seeds); exact permutation p over seeds (3 vs 3: smallest p = .10).
Written as  +.012 (95% CI: -.004 to +.028).

Output: evaluation_phrase/auto_compare/vine/compare_summary.txt and compare_runs.csv

    python compare_new_arms.py                 # vine: encoder arms vs R
    python compare_new_arms.py --plan z790     # z790: early-fusion arms vs 491-493 and the old early fusion
    python compare_new_arms.py --plan vine2    # vine run 2: z790 queue trained on vine + size controls
    python compare_new_arms.py --groups "R=multistream_bilstm-700,multistream_bilstm-701" "A1=multistream_bilstm-715"
        (ad hoc: every group minus the first)
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "unattended"))

from count_oracle_decoding import peaks_with_heights  # noqa: E402
from frame_f1_stats import bnd_f1, bootstrap_diff, macro_f1, permutation_p, run_counts, stack  # noqa: E402
from phrase_stats import PRED_ROOT, load_predictions  # noqa: E402
from src.metrics import B_TAG, BOUNDARY_TYPES, classify_gold_boundaries, match_boundaries  # noqa: E402

TOL = 5
SHORT_GAP = 12


def sgn(x):
    s = f"{x:+.3f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def num(x):
    return f"{x:.3f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.3f}"


def ci(d, lo, hi):
    return f"{sgn(d)} (95% CI: {sgn(lo)} to {sgn(hi)})"


def recall_score(c):
    """c (..., 2) = (hits, n) -> recall (0 when n = 0)."""
    return np.where(c[..., 1] > 0, c[..., 0] / np.maximum(c[..., 1], 1), 0.0)


def type_counts(run, tuned):
    """{type: {vid: (hits, n)}} on test with the run's tuned peak decoder; also ('all', vid)."""
    probs, _, gold = load_predictions(PRED_ROOT, run, "test")
    out = {t: {} for t in BOUNDARY_TYPES + ("all",)}
    for v, p in probs.items():
        idx, h = peaks_with_heights(p[B_TAG], tuned["min_dist"], tuned["sigma"])
        pred = np.sort(idx[h >= tuned["thr"]])
        cls = classify_gold_boundaries(gold[v], SHORT_GAP)
        gs = np.array([s for s, _, _ in cls], dtype=np.int64)
        ok, _, _ = match_boundaries(gs, pred, TOL)
        for t in BOUNDARY_TYPES:
            sel = np.array([c[1] == t for c in cls], dtype=bool)
            out[t][v] = np.array([ok[sel].sum(), sel.sum()], dtype=np.float64)
        out["all"][v] = np.array([ok.sum(), len(gs)], dtype=np.float64)
    return out


def load_group(runs):
    """{run: data} for the runs whose val and test predictions exist."""
    got, missing = {}, []
    for r in runs:
        try:
            counts, tuned = run_counts(PRED_ROOT, r)
            got[r] = {"counts": counts, "tuned": tuned, "types": type_counts(r, tuned)}
        except (FileNotFoundError, RuntimeError, KeyError) as e:
            missing.append(f"{r}: {e}")
    return got, missing


def plan_groups(which="vine"):
    if which == "z790":
        import plan_z790
        return plan_z790.groups_for_compare()
    if which == "vine2":
        import plan_vine2
        return plan_vine2.groups_for_compare()
    import plan
    groups = {c: plan.run_names(c) for c in ["R", "BH"] + [a for a in plan.all_arms() if a not in ("R", "BH")]}
    groups[plan.ALIAS_CODE] = plan.run_names(plan.ALIAS_CODE)
    descs = {c: s["desc"] for c, s in plan.arm_specs().items()}
    descs[plan.ALIAS_CODE] = "491-493 (trained on z790) evaluated on vine's re-extracted face"
    return groups, plan.CONTRASTS, descs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="*", default=None,
                    help='ad hoc groups "NAME=run1,run2,..." (instead of --role); the first is the reference')
    ap.add_argument("--plan", choices=["vine", "z790", "vine2"], default="vine",
                    help="vine: the encoder arms (unattended/plan.py); z790: the early-fusion arms (plan_z790.py); "
                         "vine2: run 2 on vine, the z790 queue + the size controls (plan_vine2.py)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    descs = {}
    if args.groups:
        groups = {}
        for g in args.groups:
            name, runs = g.split("=", 1)
            groups[name] = [r.strip() for r in runs.split(",") if r.strip()]
        names = list(groups)
        contrasts = [(n, names[0]) for n in names[1:]]
        tag = "adhoc"
    else:
        groups, contrasts, descs = plan_groups(args.plan)
        tag = args.plan
    out_dir = args.out_dir or os.path.join("evaluation_phrase", "auto_compare", tag)
    os.makedirs(out_dir, exist_ok=True)

    data, missing = {}, []
    for g, runs in groups.items():
        got, miss = load_group(runs)
        missing += miss
        if got:
            data[g] = got
    if not data:
        print("No group has val + test predictions yet.")
        for m in missing:
            print("  missing:", m)
        return 2

    def common_vids(split, key="frame"):
        sets = [set(d["counts"][(key, split)]) for g in data.values() for d in g.values()]
        return sorted(set.intersection(*sets))

    vids = {s: common_vids(s) for s in ("val", "test")}
    tvids = vids["test"]

    def arr(g, key, split):
        return stack([d["counts"][(key, split)] for d in data[g].values()], vids[split])

    def tarr(g, t):
        return stack([d["types"][t] for d in data[g].values()], tvids)

    lines, rows = [], []
    lines.append(f"NEW ENCODER ARMS vs the proposed model ({tag}); test {len(tvids)} videos, validation {len(vids['val'])}")
    lines.append("bF1 = boundary F1, phrase starts within +-5 frames (+-0.1 s), peak picking + threshold tuned on validation; "
                 "Frame F1 = argmax, macro O/I/B; P / R of the tuned starts; short-pause R = recall of starts after "
                 "1-12 Outside frames. Mean +- SD over seeds.")
    lines.append("")
    hdr = (f"{'group':<6} {'n':>2} {'test bF1':>14} {'test Frame F1':>14} {'P':>6} {'R':>6} {'short-pause R':>13} "
           f"{'val bF1*':>9} {'val Frame F1':>12}  description")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for g in data:
        per = []
        for r, d in data[g].items():
            c = d["counts"]
            tp, npred, ngold = np.sum([c[("bnd_peak", "test")][v] for v in tvids], axis=0)
            sp = np.sum([d["types"]["short_pause"][v] for v in tvids], axis=0)
            x = {"test_bnd": float(bnd_f1(np.array([tp, npred, ngold]))),
                 "test_frame": float(macro_f1(np.sum([c[("frame", "test")][v] for v in tvids], axis=0))),
                 "test_p": tp / npred if npred else 0.0, "test_r": tp / ngold if ngold else 0.0,
                 "test_short_r": sp[0] / sp[1] if sp[1] else 0.0,
                 "val_bnd_opt": float(bnd_f1(np.sum([c[("bnd_peak", "val")][v] for v in vids["val"]], axis=0))),
                 "val_frame": float(macro_f1(np.sum([c[("frame", "val")][v] for v in vids["val"]], axis=0)))}
            per.append(x)
            rows.append({"group": g, "run": r, **{k: round(v, 4) for k, v in x.items()},
                         "tuned": f"min_dist={d['tuned']['min_dist']} sigma={d['tuned']['sigma']} thr={d['tuned']['thr']}"})
        m = {k: np.mean([x[k] for x in per]) for k in per[0]}
        sd = {k: np.std([x[k] for x in per], ddof=1) if len(per) > 1 else 0.0 for k in per[0]}
        lines.append(f"{g:<6} {len(per):>2} {num(m['test_bnd']) + ' +- ' + num(sd['test_bnd']):>14} "
                     f"{num(m['test_frame']) + ' +- ' + num(sd['test_frame']):>14} {num(m['test_p']):>6} "
                     f"{num(m['test_r']):>6} {num(m['test_short_r']):>13} {num(m['val_bnd_opt']):>9} "
                     f"{num(m['val_frame']):>12}  {descs.get(g, '')}")
    lines.append("* tuned and scored on the validation videos (optimistic; use for selection only)")
    lines.append("")
    lines.append(f"DIFFERENCES (A minus B), paired bootstrap over videos, {args.n_boot} draws")
    seen = set()
    for a, b in contrasts:
        if a not in data or b not in data or (a, b) in seen:
            continue
        seen.add((a, b))
        res = {}
        for key, score, split in (("bnd_peak", bnd_f1, "test"), ("frame", macro_f1, "test"),
                                  ("bnd_peak", bnd_f1, "val"), ("frame", macro_f1, "val")):
            CA, CB = arr(a, key, split), arr(b, key, split)
            res[(key, split, "v")] = bootstrap_diff(CA, CB, score, n_boot=args.n_boot)
            res[(key, split, "vs")] = bootstrap_diff(CA, CB, score, n_boot=args.n_boot, resample_seeds=True)
        sp = bootstrap_diff(tarr(a, "short_pause"), tarr(b, "short_pause"), recall_score, n_boot=args.n_boot)
        perm = ""
        if len(data[a]) >= 2 and len(data[b]) >= 2:
            fa = [float(bnd_f1(arr(a, "bnd_peak", "test")[i].sum(0))) for i in range(len(data[a]))]
            fb = [float(bnd_f1(arr(b, "bnd_peak", "test")[i].sum(0))) for i in range(len(data[b]))]
            perm = f"; permutation p over seeds {permutation_p(np.array(fa), np.array(fb)):.2f}"
        lines.append(f"{a} - {b}:")
        lines.append(f"   test bF1        {ci(*res[('bnd_peak', 'test', 'v')])}   [videos + seeds: "
                     f"{ci(*res[('bnd_peak', 'test', 'vs')]).split(' (95% CI: ')[1][:-1]}]{perm}")
        lines.append(f"   test Frame F1   {ci(*res[('frame', 'test', 'v')])}   [videos + seeds: "
                     f"{ci(*res[('frame', 'test', 'vs')]).split(' (95% CI: ')[1][:-1]}]")
        lines.append(f"   test short-pause recall {ci(*sp)}")
        lines.append(f"   val  bF1*       {ci(*res[('bnd_peak', 'val', 'v')])}   val Frame F1 {ci(*res[('frame', 'val', 'v')])}")
    if missing:
        lines.append("")
        lines.append("NOT INCLUDED (no val + test predictions here):")
        lines += [f"  {m}" for m in missing]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "compare_summary.txt"), "w") as f:
        f.write(text + "\n")
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out_dir, "compare_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
