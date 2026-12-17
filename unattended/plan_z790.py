"""
plan_z790.py -- the unattended early-fusion run on z790 (vine's plan, unattended/plan.py, is not touched).

CURRENT PLAN (2026-12-15): REPLICATION of EF and SH4 on z790 with the original v3 face. vine has trained all five
arms below on its re-extracted face (run 2, plan_vine2.py: EF - R = -.008, SH4 - R = +.013 test bF1, CIs
include 0 with seeds resampled). Only EF and SH4 are queued here, against 491-493 on the same machine and face:
an independent replication (other machine, other face extraction). EF256 / EFBH / SH5 stay defined but are not
queued (PHASES). The v4 face re-extraction and X are off by default (run_z790.sh --with-v4 turns them on).

Question: is the feature-specific model better than EARLY FUSION when both have the same building blocks?
The old early-fusion arms differ from the proposed model in more than the fusion point (EF-joint / SZ-EF:
per-joint temporal conv with an identity graph, one plain Linear projection; Moryossef et al. 2023: no
temporal conv, plain Linear). The new arm EF is the proposed model (multistream_bilstm, same recipe, same
BiLSTM 4 x 256 per direction, same fusion projection and head) with ONE change: every modality is fused at
the input --
  body+hand+face keypoints -> ONE ST-GCN (2 blocks, 64 channels, shared weights) on the joint graph
  [flattened ST-GCN output | raw HaMeR 288] -> ONE shared MLP branch (Linear-LN-GELU-Dropout)
  -> fusion projection -> BiLSTM -> head                               (src/models.py, early_fusion=True)
The Moryossef et al. (2023) re-implementation stays as it is (bilstm_2023 346-348, not retrained).

  code    change against the proposed model (B+H+Fc, v3 face, 3 seeds)              runs (z790)
  EF      early fusion, shared branch width 768 (= body 256 + face 256 + HaMeR 256)  800-802
  EF256   early fusion, shared branch width 256 (about the proposed model's size)   803-805
  EFBH    early fusion without the face (B+H), width 512; partner of MS B+H 488-490 806-808
  SH5     + sign head + cascade with soft pause features, detached (old 359)         809-811  } after the
  SH4     + sign head + cascade with soft pause features (old 358)                   812-814  } EF arms
  X       491-493 (z790 weights) evaluated on the face re-extracted HERE (v4)        891-893 (no training)

SH5 / SH4: the two arms that survived the triage of old arms (validation only, leave-one-video-out tuned
peak + threshold: +.025 / +.022 boundary F1 over the pooled references, single seeds, old split), retrained
on the final split with the proposed recipe and v3 face; sign targets processed_data/BIO_tags (train only).

Face: the v3 face (face_keypoints_normalized_v3), so EF compares directly with 491-493 and the other
final-split runs of z790. The v4 re-extraction (as on vine) runs on the CPU at the same time; it gives z790
the same new face folders as vine and X: v3 vs the re-extraction on the same machine and weights.

Comparisons (compare_new_arms.py --plan z790): EF - REF, EF256 - REF, EF - EF256, EFBH - MSBH, EF - SZEF
(old early fusion, bilstm_2023 355-357), EF - EFJ (352-354), EF - MORY (346-348), REF - EF256 ... and X - REF.

    python unattended/plan_z790.py show | status | queue | make-aliases | need-eval --split val
"""
import argparse
import json
import os
import shutil
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan as P  # noqa: E402  (shared helpers: run_done, data_ready, build_entry, queue lock, ...)

ROLE = "z790"
HOSTNAME = "z790"
MODEL = P.MODEL
SEEDS = P.SEEDS
FACE_V3 = "processed_data/face_keypoints_normalized_v3"
FACE_V4N = P.FACE_V4N
Z790_REFERENCE = [491, 492, 493]
ALIAS_PREFIXES = [891, 892, 893]
ALIAS_CODE = "X"

# reference groups that already exist on z790 (evaluated if their predictions are missing)
REFERENCE_GROUPS = {
    "REF": ("multistream_bilstm", [491, 492, 493], "proposed B+H+Fc (feature-specific), final split"),
    "MSBH": ("multistream_bilstm", [488, 489, 490], "feature-specific B+H, final split"),
    "NB": ("multistream_bilstm", [494, 495, 496], "proposed without branch MLPs, final split"),
    "SZEF": ("bilstm_2023", [355, 356, 357], "old early fusion: per-joint temporal conv + Linear, BiLSTM 256"),
    "EFJ": ("bilstm_2023", [352, 353, 354], "old early fusion: per-joint temporal conv + Linear, BiLSTM 128"),
    "MORY": ("bilstm_2023", [346, 347, 348], "Moryossef et al. (2023) E1s re-implementation, my recipe"),
}


SIGN_LABELS = "processed_data/BIO_tags"
SIGN_HEAD = {"sign_head": True, "sign_loss_weight": 0.5, "sign_labels_dir": SIGN_LABELS, "sign_cascade": "tempo"}


def arm_specs():
    import queue_train_phrase as q
    ref = {**q._MS_BEST, "face_dir": FACE_V3}
    return {
        "EF": dict(phase=1, cfg={**ref, "early_fusion": True}, needs=[FACE_V3],
                   desc="early fusion: shared ST-GCN (joint graph) + shared MLP branch (768), B+H+Fc"),
        "EF256": dict(phase=1, cfg={**ref, "early_fusion": True, "early_fusion_dim": 256}, needs=[FACE_V3],
                      desc="early fusion: shared ST-GCN + shared MLP branch (256, size control), B+H+Fc"),
        "EFBH": dict(phase=1, cfg={**q._MS_CUE_STUDY, "face_dir": FACE_V3, "early_fusion": True}, needs=[],
                     desc="early fusion: shared ST-GCN + shared MLP branch (512), B+H (no face)"),
        "SH5": dict(phase=1, cfg={**ref, **SIGN_HEAD, "sign_cascade_detach": True}, needs=[FACE_V3, SIGN_LABELS],
                    desc="proposed + sign head + cascade with soft pause features, detached (old SH5, 359)"),
        "SH4": dict(phase=1, cfg={**ref, **SIGN_HEAD}, needs=[FACE_V3, SIGN_LABELS],
                    desc="proposed + sign head + cascade with soft pause features (old SH4, 358)"),
    }


PHASES = {1: ["EF", "SH4", "EF256"]}    # EF256 added 2026-12-17 (size-matched early fusion, the main early-fusion
                                         # arm); EFBH / SH5 were trained on vine (plan_vine2.py)
SLOTS = {"EF": 800, "EF256": 803, "EFBH": 806, "SH5": 809, "SH4": 812}
CONTRASTS = [("EF", "REF"), ("SH4", "REF"), ("SH4", "EF"),
             ("EF", "SZEF"), ("EF", "EFJ"), ("EF", "MORY"), ("EF", "NB"), ("SH4", "MORY"), ("REF", "MORY"),
             ("REF", "MSBH"), ("X", "REF"),
             # only if they are ever trained here (not queued now)
             ("EF256", "REF"), ("EF", "EF256"), ("EFBH", "MSBH"), ("EF", "EFBH"), ("SH5", "REF"), ("SH5", "SH4")]


def all_arms(phase=None):
    if phase is None:
        return [a for p in sorted(PHASES) for a in PHASES[p]]
    return list(PHASES.get(int(phase), []))


def run_names(code):
    if code == ALIAS_CODE:
        return [f"{MODEL}-{p}" for p in ALIAS_PREFIXES]
    if code in REFERENCE_GROUPS:
        m, ps, _ = REFERENCE_GROUPS[code]
        return [f"{m}-{p}" for p in ps]
    return [f"{MODEL}-{SLOTS[code] + i}" for i in range(len(SEEDS))]


def state_dir():
    d = os.path.join(P.STATE_ROOT, ROLE)
    os.makedirs(d, exist_ok=True)
    return d


def queue_path():
    return os.path.join(state_dir(), "queue.json")


def cmd_queue(args):
    specs = arm_specs()
    qpath = queue_path()
    att_path = os.path.join(state_dir(), "attempts.json")
    added, skipped = [], []
    with P._queue_lock(qpath):
        attempts = P._load_json(att_path, {})
        queue = P._load_json(qpath, [{"prefixes": {}}])
        if not queue or not isinstance(queue[0], dict) or "prefixes" not in queue[0]:
            queue = [{"prefixes": {}}]
        queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
        for code in all_arms(args.phase):
            spec = specs[code]
            missing = [f"{p} ({why})" for p in spec["needs"] for ok, why in [P.data_ready(p)] if not ok]
            if missing:
                skipped.append(f"{code}: data not ready: {', '.join(missing)}")
                continue
            for i, run in enumerate(run_names(code)):
                if P.run_done(run) or run in queued:
                    continue
                if P.foreign_run(run):
                    skipped.append(f"{run}: slot holds a run the pipeline did not make -- left alone")
                    continue
                if attempts.get(run, 0) >= P.MAX_ATTEMPTS:
                    skipped.append(f"{run}: failed {attempts[run]} times -- see the failed log")
                    continue
                prefix = SLOTS[code] + i
                queue.append(P.build_entry(code, spec, prefix, SEEDS[i]))
                queue[0]["prefixes"].setdefault(MODEL, [])
                if prefix not in queue[0]["prefixes"][MODEL]:
                    queue[0]["prefixes"][MODEL].append(prefix)
                attempts[run] = attempts.get(run, 0) + 1
                added.append(run)
        P._save_json(qpath, queue)
        P._save_json(att_path, attempts)
    for s in skipped:
        print(f"  skipped  {s}")
    print(f"queued {len(added)} run(s) in {qpath}: {' '.join(added) if added else '-'}")
    print(f"queue now holds {len(queue) - 1} job(s)")
    return 0


def cmd_make_aliases(args):
    """X: 491-493 as 891-893 whose config reads the face re-extracted on z790 (evaluation only)."""
    ok, why = P.data_ready(FACE_V4N)
    if not ok:
        print(f"not yet: {FACE_V4N} {why}")
        return 0
    made = []
    for src_p, dst_p in zip(Z790_REFERENCE, ALIAS_PREFIXES):
        src, dst = f"{MODEL}-{src_p}", f"{MODEL}-{dst_p}"
        if P.run_done(dst):
            continue
        if P.foreign_run(dst):
            print(f"  {dst}: slot holds a run the pipeline did not make -- left alone")
            continue
        if not P.run_done(src):
            print(f"  {src}: not here -- {dst} skipped")
            continue
        os.makedirs(os.path.join(P.EXP_DIR, dst), exist_ok=True)
        for name in ("hyperparameters.json", "hardware_summary.json"):
            p = os.path.join(P.EXP_DIR, src, name)
            if not os.path.exists(p):
                continue
            with open(p) as f:
                d = json.load(f)
            cfg = d["config"] if name == "hardware_summary.json" and "config" in d else d
            seed = cfg.get("seed", "?")
            cfg.update(face_dir=FACE_V4N, prefix=f"{dst_p}", auto_arm=ALIAS_CODE, alias_of=src,
                       description=f"AUTO-X: run {src} evaluated on the face re-extracted on z790 (v4), "
                                   f"no training [seed={seed}]")
            if name == "hardware_summary.json":
                d["description"] = cfg["description"]
            P._save_json(os.path.join(P.EXP_DIR, dst, name), d)
        shutil.copyfile(os.path.join(P.MODEL_DIR, f"{src}.pth"), os.path.join(P.MODEL_DIR, f"{dst}.pth"))
        made.append(dst)
    print(f"aliases made: {' '.join(made) if made else '-'}")
    return 0


def cmd_need_eval(args):
    """Finished runs without saved predictions for the split, for ONE model name -> prefixes."""
    runs = [r for c in all_arms() for r in run_names(c)] + run_names(ALIAS_CODE)
    runs += [r for c in REFERENCE_GROUPS for r in run_names(c)]
    out = [r for r in runs if r.rsplit("-", 1)[0] == args.model and P.run_done(r)
           and not P.has_predictions(r, args.split)]
    print(" ".join(r.rsplit("-", 1)[1] for r in out))
    return 0


def groups_for_compare():
    """{code: runs}, contrasts, descriptions -- for compare_new_arms.py --plan z790."""
    specs = arm_specs()
    groups = {c: run_names(c) for c in ["REF"] + all_arms() + [k for k in REFERENCE_GROUPS if k != "REF"]}
    if any(P.run_done(r) for r in run_names(ALIAS_CODE)):         # X exists only with --with-v4
        groups[ALIAS_CODE] = run_names(ALIAS_CODE)
    descs = {c: s["desc"] for c, s in specs.items()}
    descs.update({c: d for c, (_, _, d) in REFERENCE_GROUPS.items()})
    descs[ALIAS_CODE] = "491-493 (z790 weights) on the face re-extracted on z790"
    return groups, CONTRASTS, descs


def cmd_status(args):
    specs = arm_specs()
    queue = P._load_json(queue_path(), [{}])
    queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
    attempts = P._load_json(os.path.join(state_dir(), "attempts.json"), {})
    lines = [f"# Unattended early-fusion runs on {socket.gethostname()}, {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| group | what | run | state | val pred | test pred |", "|---|---|---|---|---|---|"]
    rows = [(c, specs[c]["desc"]) for c in all_arms()] + [(ALIAS_CODE, "491-493 on the face re-extracted on z790")]
    rows += [(c, d) for c, (_, _, d) in REFERENCE_GROUPS.items()]
    for code, desc in rows:
        for run in run_names(code):
            if P.run_done(run):
                st = "done" if code in PHASES[1] else "ready"
            elif run in queued:
                st = "queued"
            elif code in REFERENCE_GROUPS:
                st = "MISSING here"
            elif P.foreign_run(run):
                st = "slot taken (not AUTO)"
            elif attempts.get(run, 0) >= P.MAX_ATTEMPTS:
                st = f"FAILED x{attempts[run]}"
            elif os.path.exists(os.path.join(P.EXP_DIR, run, "hyperparameters.json")):
                st = "training now / interrupted"
            else:
                st = "not started"
            lines.append(f"| {code} | {desc.replace('|', '/')} | {run} | {st} | "
                         f"{'yes' if P.has_predictions(run, 'val') else '-'} | "
                         f"{'yes' if P.has_predictions(run, 'test') else '-'} |")
    print("\n".join(lines))
    return 0


def cmd_show(args):
    specs = arm_specs()
    print(f"early-fusion plan for {HOSTNAME} (this host: {socket.gethostname()})")
    for c in all_arms():
        rn = run_names(c)
        print(f"  {c:<6} {rn[0]}..{rn[-1].rsplit('-', 1)[1]}  {specs[c]['desc']}")
        for p in specs[c]["needs"]:
            print(f"         needs {p}: {P.data_ready(p)[1]}")
    print(f"  X      {run_names(ALIAS_CODE)[0]}..{ALIAS_PREFIXES[-1]}  491-493 evaluated on {FACE_V4N} (after the extraction)")
    for c, (m, ps, d) in REFERENCE_GROUPS.items():
        have = sum(P.run_done(r) for r in run_names(c))
        print(f"  {c:<6} {m}-{ps[0]}..{ps[-1]}  {d}  ({have}/3 here)")
    return 0


def main():
    os.chdir(P.REPO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("queue", "status", "show", "make-aliases", "need-eval"):
        p = sub.add_parser(name)
        if name == "queue":
            p.add_argument("--phase", type=int, default=1)
        if name == "need-eval":
            p.add_argument("--split", choices=["val", "test"], required=True)
            p.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    return {"queue": cmd_queue, "status": cmd_status, "show": cmd_show, "make-aliases": cmd_make_aliases,
            "need-eval": cmd_need_eval}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
