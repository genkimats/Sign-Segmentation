"""
include_removed_videos.py -- bring removed videos back into TRAIN by a fixed rule.

Candidates: videos in "dataset_splits copy.json" (the original list) that are not in dataset_splits.json.
A candidate is added to the train split only if ALL rules hold (checked from the files, nothing assumed):

  R1 phrases   a phrase label file exists (processed_data/BIO_tags_phrase_v2) with at least 1 phrase.
               A camera whose signer has no translation teaches nothing about phrase starts.
  R2 files     keypoints and kinematic files exist; the HaMeR file loads and is not empty; the face file
               (face_keypoints_normalized_v3, the head-crop extraction) exists and has as many frames as the
               labels -- i.e. the training loader would load it (same checks as src/dataset.py).
  R3 hands     at least one hand detected in >= 50% of frames (HaMeR file: all-zero rotations = no hand
               box from MediaPipe = no detection; not interpolated). Videos already in training: max 44%
               of frames without a hand, so the rule does not contradict the current split.
  R4 face      face detected in >= 50% of frames (v3 _detection mask, real detections only).
  R5 no leak   no video of the same conversation (document) is in val or test.

The same R1-R4 are also checked for every video ALREADY in the split and violations are listed -- report
only, nothing is removed (so val/test stay as they are).

    python include_removed_videos.py --dry-run          # show decisions, write nothing
    python include_removed_videos.py                    # update dataset_splits.json (backup kept)
Output: evaluation_phrase/include_removed/report.txt, decisions.csv; dataset_splits.json (+ backup
dataset_splits_before_include.json)
"""
import argparse
import csv
import json
import os
import shutil
import sys

import numpy as np

PHRASE_DIR = "processed_data/BIO_tags_phrase_v2"
KP_DIR = "processed_data/keypoints"
KIN_DIR = "processed_data/kinematic_features"
HAMER_DIR = "processed_data/hamer_features"
FACE_DIR = "processed_data/face_keypoints_normalized_v3"
MIN_HAND = 0.50
MIN_FACE = 0.50


def doc_of(v):
    return v.rsplit("_", 1)[0].split("-")[0]


def check(v):
    r = {"video": v}
    lab_p = os.path.join(PHRASE_DIR, f"{v}.npy")
    if os.path.exists(lab_p):
        lab = np.load(lab_p)
        prev = np.r_[0, lab[:-1]]
        r["phrases"] = int(((lab == 2) | ((lab == 1) & (prev == 0))).sum())
        r["T"] = int(len(lab))
    else:
        r["phrases"], r["T"] = 0, None
    r["R1"] = r["phrases"] >= 1

    miss = [n for n, p in (("keypoints", os.path.join(KP_DIR, f"{v}.npy")), ("kinematic", os.path.join(KIN_DIR, f"{v}.pt")))
            if not os.path.exists(p)]
    r["hand_detected"] = np.nan
    hp = os.path.join(HAMER_DIR, f"{v}_hamer.pt")
    if not os.path.exists(hp):
        miss.append("hamer")
    else:
        try:
            import torch
            h = torch.load(hp, weights_only=False)
            go = np.asarray(h["global_orient"])
            if len(go) == 0:
                miss.append("hamer empty")
            else:
                det = np.abs(go.reshape(len(go), 2, -1)).sum(axis=2) > 0
                r["hand_detected"] = float(det.any(axis=1).mean())
        except Exception as e:                                   # noqa: BLE001
            miss.append(f"hamer load error ({str(e)[:40]})")
    r["face_detected"] = np.nan
    fp = os.path.join(FACE_DIR, f"{v}.npy")
    if not os.path.exists(fp):
        miss.append("face v3")
    else:
        Tf = int(np.load(fp, mmap_mode="r").shape[0])
        if r["T"] is not None and Tf != r["T"]:
            miss.append(f"face frames {Tf} != label frames {r['T']}")
        dp = os.path.join(FACE_DIR, "_detection", f"{v}.npy")
        if os.path.exists(dp):
            r["face_detected"] = float(np.load(dp).mean())
        else:
            miss.append("face v3 _detection")
    r["problems"] = "; ".join(miss)
    r["R2"] = not miss
    r["R3"] = bool(np.isfinite(r["hand_detected"]) and r["hand_detected"] >= MIN_HAND)
    r["R4"] = bool(np.isfinite(r["face_detected"]) and r["face_detected"] >= MIN_FACE)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="dataset_splits copy.json")
    ap.add_argument("--split-file", default="dataset_splits.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join("evaluation_phrase", "include_removed"))
    args = ap.parse_args()

    with open(args.source) as f:
        source = {v.replace(".npy", "") for vs in json.load(f).values() for v in vs}
    with open(args.split_file) as f:
        splits = json.load(f)
    current = {v.replace(".npy", ""): k for k, vs in splits.items() for v in vs}
    heldout_docs = {doc_of(v) for v, k in current.items() if k in ("val", "test")}
    candidates = sorted(source - set(current))

    rows, add = [], []
    for v in candidates:
        r = check(v)
        r["R5"] = doc_of(v) not in heldout_docs
        failed = [k for k in ("R1", "R2", "R3", "R4", "R5") if not r[k]]
        r["decision"] = "ADD to train" if not failed else "skip (" + ",".join(failed) + ")"
        rows.append(r)
        if not failed:
            add.append(v)

    cur_rows = [check(v) for v in sorted(current)]
    viol = [(r, current[r["video"]], [k for k in ("R1", "R2", "R3", "R4") if not r[k]]) for r in cur_rows]
    viol = [x for x in viol if x[2]]

    f = lambda x: f"{100 * x:5.1f}" if isinstance(x, float) and np.isfinite(x) else "    -"
    L = [f"Candidates: {len(candidates)} videos in '{args.source}' but not in {args.split_file}",
         f"Rules: R1 >=1 phrase | R2 loader files OK (face = {FACE_DIR}) | R3 hand in >= {MIN_HAND:.0%} of frames "
         f"| R4 face in >= {MIN_FACE:.0%} of frames | R5 conversation not in val/test", "",
         f"{'video':<30s} {'phr':>4s} {'hand%':>6s} {'face%':>6s}  decision | problems"]
    for r in rows:
        L.append(f"{r['video']:<30s} {r['phrases']:>4d} {f(r['hand_detected']):>6s} {f(r['face_detected']):>6s}  "
                 f"{r['decision']} | {r['problems'] or '-'}")
    counts = {}
    for r in rows:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    L += ["", "Summary: " + ", ".join(f"{k}: {n}" for k, n in sorted(counts.items())),
          f"Train: {len(splits['train'])} -> {len(splits['train']) + len(add)} videos", "",
          f"Videos ALREADY in the split that break R1-R4 (report only, not removed): {len(viol)}"]
    for r, sp, fl in viol:
        L.append(f"  {r['video']:<30s} {sp:<5s} {','.join(fl)}  hand {f(r['hand_detected'])}%  face "
                 f"{f(r['face_detected'])}%  {r['problems']}")

    os.makedirs(args.out_dir, exist_ok=True)
    txt = "\n".join(L)
    print(txt)
    with open(os.path.join(args.out_dir, "report.txt"), "w") as fh:
        fh.write(txt + "\n")
    keys = ["video", "decision", "phrases", "T", "hand_detected", "face_detected", "R1", "R2", "R3", "R4", "R5", "problems"]
    with open(os.path.join(args.out_dir, "decisions.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if args.dry_run:
        print("\n(dry run: dataset_splits.json not changed)")
        return 0
    backup = os.path.join(os.path.dirname(os.path.abspath(args.split_file)), "dataset_splits_before_include.json")
    if not os.path.exists(backup):
        shutil.copy(args.split_file, backup)
    splits["train"] = splits["train"] + [f"{v}.npy" for v in add]
    allv = [v for vs in splits.values() for v in vs]
    assert len(allv) == len(set(allv)), "duplicate video across splits"
    with open(args.split_file, "w") as fh:
        json.dump(splits, fh, indent=4)
    print(f"\nadded {len(add)} videos to train; {args.split_file} updated (backup: {backup})")
    return 0


if __name__ == "__main__":
    sys.exit(main())