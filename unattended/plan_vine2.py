"""
plan_vine2.py -- second unattended run on vine-B660 (z790 cannot be reached). Two parts:
(unattended/plan.py, the first vine run, and plan_z790.py are not touched.)

1. TRAIN the z790 queue here (early fusion + sign head), on the face re-extracted here
   (face_keypoints_normalized_v4 = the v3 procedure). Reference: R 700-702 and BH 727-729 from the first run,
   trained on this machine with the same face, so these contrasts stay within one machine.

  code   change against the proposed model (R)                                          runs (vine)
  EF     early fusion: ONE ST-GCN on the joint graph + ONE MLP branch (768), B+H+Fc      multistream_bilstm-730..732
  EF256  EF with a 256-wide shared branch (size control for EF)                          733..735
  EFBH   EF without the face (B+H), branch 512; partner of BH                            736..738
  SH5    + sign head + cascade with soft pause features, detached (old 359)              739..741
  SH4    + sign head + cascade with soft pause features (old 358)                        742..744

2. EVALUATE the size controls -- trained on z790 on the final split (in git), never compared. No training:
   the z790 checkpoints are evaluated here. Runs with a face stream get an alias whose config reads this
   machine's face (as X: 491-493 on v4 gave exactly the z790 numbers), the others are evaluated as they are.
   Their reference is X (491-493 weights), so these contrasts stay within the z790-trained runs.

  code   z790 runs                 what                                                  evaluated here as
  X      multistream_bilstm-491..493  proposed                                           multistream_bilstm-791..793 (exists)
  NBX    multistream_bilstm-494..496  proposed without branch MLPs                       multistream_bilstm-794..796
  EFJX   bilstm_2023-352..354         old early fusion B+F+H, per-joint conv, BiLSTM 128 bilstm_2023-794..796
  SZEFX  bilstm_2023-355..357         the same with BiLSTM 256 per direction (size-matched) bilstm_2023-797..799
  MORY   bilstm_2023-346..348         Moryossef et al. (2023) E1s, my recipe             as is
  SZMS   bilstm_2023-349..351         MORY with BiLSTM 256 per direction (size-matched)  as is
  MSB    multistream_bilstm-485..487  feature-specific, body + hand keypoints only       as is
  MSBH   multistream_bilstm-488..490  feature-specific B+H                               as is

3. MORE SEEDS (phase 2, added 2026-12-15): R, EF and SH4 had CIs that include 0 when seeds are resampled
   (3 seeds, permutation p >= .10). Three new seeds (314, 1618, 2718) for each, same configs, trained on vine,
   interleaved by seed (R, EF, SH4 with seed 314, then 1618, then 2718) so a stop leaves the arms balanced.

  code   = config of                                                                    runs (vine)
  Rb     R  (proposed, 700-702)                                                         multistream_bilstm-745..747
  EFb    EF (730-732)                                                                   748..750
  SH4b   SH4 (742-744)                                                                  751..753

   Compared as 6-seed groups R6 = R + Rb, EF6 = EF + EFb, SH46 = SH4 + SH4b (exact permutation over 6 vs 6
   seeds: smallest p = .002), and the new seeds alone as a replication (EFb - Rb, SH4b - Rb).

4. EF256 MORE SEEDS (phase 3, added 2026-12-17): the size-matched early fusion EF256 (shared MLP 256, 7.58M) is
   now the main early-fusion arm. Three more seeds (314, 1618, 2718), same config, against Rb:
  EF256b = EF256 (733-735)                                                              multistream_bilstm-754..756
   Compared as EF256_6 = EF256 + EF256b vs R6, and EF256b - Rb alone.

Moryossef gap ladder (z790 weights, same inputs at each step):
  MORY -> SZMS (BiLSTM width) -> MSB (feature-specific encoder) -> MSBH (+ HaMeR) -> X (+ face)

Every trained arm: final-split recipe, 3 seeds (42, 123, 2024), best epoch by validation Frame F1.

    python unattended/plan_vine2.py show | status | queue | make-aliases | need-eval --split val [--model bilstm_2023]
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

ROLE = "vine2"
HOSTNAME = "vine-B660"
MS, BL = "multistream_bilstm", "bilstm_2023"
SEEDS = P.SEEDS
SEEDS2 = (314, 1618, 2718)                            # phase 2: three more seeds
FACE = P.FACE_V4N                                    # the v3 face re-extracted on this machine
SIGN_LABELS = "processed_data/BIO_tags"
SIGN_HEAD = {"sign_head": True, "sign_loss_weight": 0.5, "sign_labels_dir": SIGN_LABELS, "sign_cascade": "tempo"}

# existing runs, used as they are: {code: (model, prefixes, description)}
REFERENCE_GROUPS = {
    "R": (MS, [700, 701, 702], "proposed B+H+Fc, trained on vine (v4 face): reference for part 1"),
    "BH": (MS, [727, 728, 729], "feature-specific B+H (no face), trained on vine"),
    "X": (MS, [791, 792, 793], "proposed 491-493 (z790 weights) on vine's face: reference for part 2"),
    "MORY": (BL, [346, 347, 348], "Moryossef et al. (2023) E1s re-implementation, my recipe, BiLSTM 128 (z790)"),
    "SZMS": (BL, [349, 350, 351], "Moryossef et al. E1s with BiLSTM 256 per direction, size-matched (z790)"),
    "MSB": (MS, [485, 486, 487], "feature-specific, body + hand keypoints only (z790)"),
    "MSBH": (MS, [488, 489, 490], "feature-specific B+H (z790)"),
}
# z790 runs with a face stream, evaluated on vine's face through an alias: {code: (model, src, dst, desc)}
ALIAS_GROUPS = {
    "NBX": (MS, [494, 495, 496], [794, 795, 796], "proposed without branch MLPs (z790 494-496), size control"),
    "EFJX": (BL, [352, 353, 354], [794, 795, 796],
             "old early fusion B+F+H: per-joint temporal conv + Linear, BiLSTM 128 (z790 352-354)"),
    "SZEFX": (BL, [355, 356, 357], [797, 798, 799],
              "old early fusion B+F+H, BiLSTM 256 per direction, size-matched (z790 355-357)"),
}


def arm_specs():
    import queue_train_phrase as q
    ref = {**q._MS_BEST, "face_dir": FACE}
    specs = {
        "EF": dict(cfg={**ref, "early_fusion": True}, needs=[FACE],
                   desc="early fusion: shared ST-GCN (joint graph) + shared MLP branch (768), B+H+Fc"),
        "EF256": dict(cfg={**ref, "early_fusion": True, "early_fusion_dim": 256}, needs=[FACE],
                      desc="early fusion: shared ST-GCN + shared MLP branch (256, size control), B+H+Fc"),
        "EFBH": dict(cfg={**q._MS_CUE_STUDY, "face_dir": FACE, "early_fusion": True}, needs=[],
                     desc="early fusion: shared ST-GCN + shared MLP branch (512), B+H (no face)"),
        "SH5": dict(cfg={**ref, **SIGN_HEAD, "sign_cascade_detach": True}, needs=[FACE, SIGN_LABELS],
                    desc="proposed + sign head + cascade with soft pause features, detached (old SH5, 359)"),
        "SH4": dict(cfg={**ref, **SIGN_HEAD}, needs=[FACE, SIGN_LABELS],
                    desc="proposed + sign head + cascade with soft pause features (old SH4, 358)"),
    }
    specs["Rb"] = dict(cfg=dict(ref), needs=[FACE],
                       desc="proposed B+H+Fc (= R), seeds 314 / 1618 / 2718")
    specs["EFb"] = dict(specs["EF"], desc=specs["EF"]["desc"] + ", seeds 314 / 1618 / 2718")
    specs["SH4b"] = dict(specs["SH4"], desc=specs["SH4"]["desc"] + ", seeds 314 / 1618 / 2718")
    specs["EF256b"] = dict(specs["EF256"], desc=specs["EF256"]["desc"] + ", seeds 314 / 1618 / 2718")
    return specs


PHASES = {1: ["EF", "EF256", "EFBH", "SH5", "SH4"],         # trained in this order
          2: ["Rb", "EFb", "SH4b"],                         # interleaved by seed
          3: ["EF256b"]}                                    # size-matched early fusion, 3 more seeds
SLOTS = {"EF": 730, "EF256": 733, "EFBH": 736, "SH5": 739, "SH4": 742,
         "Rb": 745, "EFb": 748, "SH4b": 751, "EF256b": 754}
POOLED = {"R6": ("R", "Rb", "proposed (R), 6 seeds"), "EF6": ("EF", "EFb", "early fusion (EF), 6 seeds"),
          "EF256_6": ("EF256", "EF256b", "size-matched early fusion (EF256), 6 seeds"),
          "SH46": ("SH4", "SH4b", "proposed + sign head (SH4), 6 seeds")}
CONTRASTS = [
    # part 1: early fusion and sign head (all trained on vine)
    ("EF", "R"), ("EF256", "R"), ("EF", "EF256"), ("EFBH", "BH"), ("EF", "EFBH"), ("R", "BH"),
    ("SH5", "R"), ("SH4", "R"), ("SH5", "SH4"),
    # part 2: size controls (all z790 weights)
    ("X", "NBX"), ("X", "SZEFX"), ("SZEFX", "EFJX"), ("X", "EFJX"), ("X", "MORY"),
    # Moryossef gap ladder (z790 weights)
    ("SZMS", "MORY"), ("MSB", "SZMS"), ("MSBH", "MSB"), ("X", "MSBH"),
    # across parts (different machines: retraining noise about +-.01, see X - R)
    ("EF", "SZEFX"), ("X", "R"),
    # phase 2: 6 seeds, and the new seeds alone (replication)
    ("EF6", "R6"), ("SH46", "R6"), ("EFb", "Rb"), ("SH4b", "Rb"), ("Rb", "R"),
    # phase 3: size-matched early fusion, 6 seeds
    ("EF256_6", "R6"), ("EF256b", "Rb"), ("EF6", "EF256_6"),
]


def seeds_of(code):
    return SEEDS2 if (code in PHASES[2] or code in PHASES[3]) else SEEDS


def all_arms(phase=None):
    if phase is None:
        return [a for p in sorted(PHASES) for a in PHASES[p]]
    return list(PHASES.get(int(phase), []))


def run_names(code):
    if code in REFERENCE_GROUPS:
        m, ps, _ = REFERENCE_GROUPS[code]
        return [f"{m}-{p}" for p in ps]
    if code in ALIAS_GROUPS:
        m, _, dst, _ = ALIAS_GROUPS[code]
        return [f"{m}-{p}" for p in dst]
    if code in POOLED:
        a, b, _ = POOLED[code]
        return run_names(a) + run_names(b)
    return [f"{MS}-{SLOTS[code] + i}" for i in range(len(seeds_of(code)))]


def all_groups():
    return all_arms() + list(REFERENCE_GROUPS) + list(ALIAS_GROUPS)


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
        phases = sorted(PHASES) if args.phase is None else [args.phase]
        order = []
        for ph in phases:
            ready = []
            for code in PHASES[ph]:
                missing = [f"{p} ({why})" for p in specs[code]["needs"] for ok, why in [P.data_ready(p)] if not ok]
                if missing:
                    skipped.append(f"{code}: data not ready: {', '.join(missing)}")
                else:
                    ready.append(code)
            if ph == 1:
                order += [(c, i) for c in ready for i in range(len(seeds_of(c)))]
            else:                                     # interleaved by seed: a stop leaves the arms balanced
                order += [(c, i) for i in range(3) for c in ready]
        for code, i in order:
            spec = specs[code]
            for run in [run_names(code)[i]]:
                if P.run_done(run) or run in queued:
                    continue
                if P.foreign_run(run):
                    skipped.append(f"{run}: slot holds a run the pipeline did not make -- left alone")
                    continue
                if attempts.get(run, 0) >= P.MAX_ATTEMPTS:
                    skipped.append(f"{run}: failed {attempts[run]} times -- see the failed log")
                    continue
                prefix = SLOTS[code] + i
                queue.append(P.build_entry(code, spec, prefix, seeds_of(code)[i]))
                queue[0]["prefixes"].setdefault(MS, [])
                if prefix not in queue[0]["prefixes"][MS]:
                    queue[0]["prefixes"][MS].append(prefix)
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
    """NBX / EFJX / SZEFX: z790 face runs copied under new names whose config reads vine's face (evaluation only)."""
    ok, why = P.data_ready(FACE)
    if not ok:
        print(f"not yet: {FACE} {why}")
        return 1
    made, problems = [], []
    for code, (m, srcs, dsts, _) in ALIAS_GROUPS.items():
        for src_p, dst_p in zip(srcs, dsts):
            src, dst = f"{m}-{src_p}", f"{m}-{dst_p}"
            if P.run_done(dst):
                continue
            if P.foreign_run(dst):
                problems.append(f"{dst}: slot holds a run the pipeline did not make -- left alone")
                continue
            if not P.run_done(src):
                problems.append(f"{src}: not here (git pull) -- {dst} skipped")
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
                cfg.update(face_dir=FACE, prefix=f"{dst_p}", auto_arm=code, alias_of=src,
                           description=f"AUTO-{code}: run {src} (z790) evaluated on vine's face (v4), "
                                       f"no training [seed={seed}]")
                if name == "hardware_summary.json":
                    d["description"] = cfg["description"]
                P._save_json(os.path.join(P.EXP_DIR, dst, name), d)
            shutil.copyfile(os.path.join(P.MODEL_DIR, f"{src}.pth"), os.path.join(P.MODEL_DIR, f"{dst}.pth"))
            made.append(dst)
    for s in problems:
        print(f"  {s}")
    print(f"aliases made: {' '.join(made) if made else '-'}")
    return 0


def cmd_need_eval(args):
    """Finished runs without saved predictions for the split, for ONE model name -> prefixes."""
    runs = [r for c in all_groups() for r in run_names(c)]
    out = [r for r in runs if r.rsplit("-", 1)[0] == args.model and P.run_done(r)
           and not P.has_predictions(r, args.split)]
    print(" ".join(r.rsplit("-", 1)[1] for r in out))
    return 0


def _descs():
    descs = {c: s["desc"] for c, s in arm_specs().items()}
    descs.update({c: d for c, (_, _, d) in REFERENCE_GROUPS.items()})
    descs.update({c: d for c, (_, _, _, d) in ALIAS_GROUPS.items()})
    descs.update({c: d for c, (_, _, d) in POOLED.items()})
    return descs


def groups_for_compare():
    """{code: runs}, contrasts, descriptions -- for compare_new_arms.py --plan vine2."""
    order = ["R", "BH"] + all_arms() + list(POOLED) + ["X", "NBX", "EFJX", "SZEFX", "MORY", "SZMS", "MSB", "MSBH"]
    return {c: run_names(c) for c in order}, CONTRASTS, _descs()


def cmd_status(args):
    descs = _descs()
    queue = P._load_json(queue_path(), [{}])
    queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
    attempts = P._load_json(os.path.join(state_dir(), "attempts.json"), {})
    lines = [f"# Unattended run 2 on {socket.gethostname()} (z790 queue + size controls), "
             f"{time.strftime('%Y-%m-%d %H:%M')}", "",
             "| group | what | run | state | val pred | test pred |", "|---|---|---|---|---|---|"]
    for code in groups_for_compare()[0]:
        if code in POOLED:
            continue
        for run in run_names(code):
            if P.run_done(run):
                st = "done" if code in SLOTS else "ready"
            elif run in queued:
                st = "queued"
            elif code in ALIAS_GROUPS:
                st = "alias not made yet"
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
            lines.append(f"| {code} | {descs[code].replace('|', '/')} | {run} | {st} | "
                         f"{'yes' if P.has_predictions(run, 'val') else '-'} | "
                         f"{'yes' if P.has_predictions(run, 'test') else '-'} |")
    print("\n".join(lines))
    return 0


def cmd_show(args):
    specs = arm_specs()
    print(f"run 2 plan for {HOSTNAME} (this host: {socket.gethostname()})")
    print(" train:")
    for c in all_arms():
        rn = run_names(c)
        print(f"  {c:<6} {rn[0]}..{rn[-1].rsplit('-', 1)[1]}  {specs[c]['desc']}")
        for p in specs[c]["needs"]:
            print(f"         needs {p}: {P.data_ready(p)[1]}")
    print(" evaluate only:")
    for c, (m, ps, d) in REFERENCE_GROUPS.items():
        have = sum(P.run_done(r) for r in run_names(c))
        print(f"  {c:<6} {m}-{ps[0]}..{ps[-1]}  {d}  ({have}/3 here)")
    for c, (m, srcs, dsts, d) in ALIAS_GROUPS.items():
        have = sum(P.run_done(f"{m}-{p}") for p in srcs)
        print(f"  {c:<6} {m}-{dsts[0]}..{dsts[-1]} <- {srcs[0]}..{srcs[-1]}  {d}  ({have}/3 sources here)")
    return 0


def main():
    os.chdir(P.REPO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("queue", "status", "show", "make-aliases", "need-eval"):
        p = sub.add_parser(name)
        if name == "queue":
            p.add_argument("--phase", type=int, default=None, help="default: every phase")
        if name == "need-eval":
            p.add_argument("--split", choices=["val", "test"], required=True)
            p.add_argument("--model", default=MS)
    args = ap.parse_args()
    return {"queue": cmd_queue, "status": cmd_status, "show": cmd_show, "make-aliases": cmd_make_aliases,
            "need-eval": cmd_need_eval}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
