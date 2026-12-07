"""
plan.py -- what the unattended pipeline trains, on which machine, under which run names.

Single source of truth for unattended/run_all.sh, unattended/preflight.py, compare_new_arms.py and
signal_check.py. Every arm is the final-split proposed recipe (multistream_bilstm, B+H+Fc, window 512,
class weights [1, 1.1, 8.5], best epoch by validation Frame F1) plus ONE change; 3 seeds each. Reference:
multistream_bilstm 491-493 (z790). Arms trained on vine-B660 get their own same-machine reference (R).

  code  phase  change against the proposed model                                   new data
  A0    1      + head stream v0 (cue stream, 9 ch.)                                cues_head_v0 (from the v3 crop files)
  D1    1      face per articulator, multi-rate (eyes 0.34 s, mouth 0.66 s, brows 1.3 s)   none
  D2    1      face per articulator, all 0.34 s (control for D1)                    none
  E     1      neutral-face-subtracted face points                                  face_keypoints_neutral_v3
  R     1      nothing (same-machine reference, vine only)                          none
  A1    2      + head stream from the rigid fit (cue stream, 7 ch.)                 cues_head_v4 (v4 re-extraction)
  B     2      frontalized face points + head stream                                face_keypoints_frontal_v4, cues_head_v4
  C1    2      B+H (no face points) + separate head / blendshape encoders           cues_head_blend_v4
  C2    2      proposed + separate head / blendshape encoders (GroupedCueBranch)    cues_head_blend_v4

Run names are FIXED (multistream_bilstm-<prefix>), so a restart never renames or duplicates a run:
  z790        A0 600-602  A1 603-605  B 606-608  C1 609-611  C2 612-614  D1 615-617  D2 618-620  E 621-623
  vine-B660   R 700-702   D1 703-705  D2 706-708  E 709-711   A0 712-714
(prefixes 600-799 are far above the last manual run, 496; a slot whose folder holds a run that is not
an AUTO run is never overwritten.)

Commands (from the repo root):
  python unattended/plan.py queue  --role z790 --phase 1 [--take-vine-arms]   # add unfinished runs to the queue
  python unattended/plan.py runs   --role z790 [--phase 2] [--state done|todo] [--format prefixes]
  python unattended/plan.py need-eval --role z790 --split test                # done runs without predictions
  python unattended/plan.py status --role z790
  python unattended/plan.py show   --role vine                                # the plan, no side effects
"""
import argparse
import json
import os
import socket
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
# every path below is relative to the repo root: run from there (main() changes into it)

MODEL = "multistream_bilstm"
SEEDS = (42, 123, 2024)
MAX_ATTEMPTS = 2                         # a run that failed twice is left alone (see the failed log)
EXP_DIR, MODEL_DIR = "experiments_phrase", "saved_models_phrase"
PRED_ROOT = os.path.join("evaluation_phrase", "predictions")
STATE_ROOT = os.path.join("unattended", "state")

# ---------------------------------------------------------------------------------------------- data
FACE_V3 = "processed_data/face_keypoints_normalized_v3"
CROP_V3 = "processed_data/face_keypoints_crop"
HEAD_V0 = "processed_data/cues_head_v0"
NEUTRAL_V3 = "processed_data/face_keypoints_neutral_v3"
FACE_V4 = "processed_data/face_v4"
HEAD_V4 = "processed_data/cues_head_v4"
HEAD_BLEND_V4 = "processed_data/cues_head_blend_v4"
FRONTAL_V4 = "processed_data/face_keypoints_frontal_v4"

REFERENCE_RUNS = [f"{MODEL}-{p}" for p in (491, 492, 493)]     # final split, proposed, z790

# ---------------------------------------------------------------------------------------------- arms
def _cue(cue_dir, **extra):
    return {"use_stream_cues": True, "use_cue_features": True, "cue_dir": cue_dir, "cue_set": "file",
            "cue_proj_dim": 128, "cue_temporal_kernel": 9, **extra}


def arm_specs():
    """{code: {phase, desc, cfg, needs}} -- cfg is the queue entry before defaults / seed / prefix."""
    import queue_train_phrase as q            # arms and defaults of the manual queue (no prompts on import)
    ref = {**q._MS_BEST, "face_dir": FACE_V3}
    groups = [["head_", 128], ["bs_", 128]]
    return {
        "R": dict(phase=1, cfg=dict(ref), needs=[FACE_V3],
                  desc="proposed B+H+Fc (v3), same-machine reference"),
        "A0": dict(phase=1, cfg={**ref, **_cue(HEAD_V0)}, needs=[FACE_V3, HEAD_V0],
                   desc="proposed + head stream v0 (eye-line pose from the v3 crop files)"),
        "D1": dict(phase=1, cfg={**ref, "face_encoder": "regions",
                                 "face_region_dilations": {"eyes": 1, "mouth": 2, "brows": 4}},
                   needs=[FACE_V3], desc="face per articulator, multi-rate (eyes 0.34 s, mouth 0.66 s, brows 1.3 s), v3"),
        "D2": dict(phase=1, cfg={**ref, "face_encoder": "regions",
                                 "face_region_dilations": {"eyes": 1, "mouth": 1, "brows": 1}},
                   needs=[FACE_V3], desc="face per articulator, all 0.34 s (control for D1), v3"),
        "E": dict(phase=1, cfg={**ref, "face_dir": NEUTRAL_V3}, needs=[NEUTRAL_V3],
                  desc="proposed, neutral-face-subtracted face points (v3 minus the video median face)"),
        "A1": dict(phase=2, cfg={**ref, **_cue(HEAD_V4)}, needs=[FACE_V3, HEAD_V4],
                   desc="proposed + head stream (rigid fit on the v4 anchor points)"),
        "B": dict(phase=2, cfg={**ref, "face_dir": FRONTAL_V4, **_cue(HEAD_V4)}, needs=[FRONTAL_V4, HEAD_V4],
                  desc="frontalized face points (v4) + head stream"),
        "C1": dict(phase=2, cfg={**q._MS_CUE_STUDY, **_cue(HEAD_BLEND_V4, cue_groups=groups)},
                   needs=[HEAD_BLEND_V4],
                   desc="B+H + separate head and blendshape encoders in the cue stream (no face points)"),
        "C2": dict(phase=2, cfg={**ref, **_cue(HEAD_BLEND_V4, cue_groups=groups)}, needs=[FACE_V3, HEAD_BLEND_V4],
                   desc="proposed + separate head and blendshape encoders in the cue stream"),
    }


ROLE_ARMS = {                                 # default split of the work
    "z790": {1: ["A0"], 2: ["A1", "B", "C1", "C2"]},
    "vine": {1: ["R", "D1", "D2", "E"]},
}
TAKE_VINE_ARMS = ["D1", "D2", "E"]           # z790 --take-vine-arms: vine is not ready, z790 trains these too
SLOTS = {
    "z790": {"A0": 600, "A1": 603, "B": 606, "C1": 609, "C2": 612, "D1": 615, "D2": 618, "E": 621},
    "vine": {"R": 700, "D1": 703, "D2": 706, "E": 709, "A0": 712},
}
HOSTNAMES = {"z790": "z790", "vine": "vine-B660"}

# reference group per role, and the contrasts compare_new_arms.py reports (A minus B)
ROLE_REFERENCE = {"z790": ("REF", REFERENCE_RUNS), "vine": ("R", None)}
CONTRASTS = [("A0", "REF"), ("A1", "REF"), ("A1", "A0"), ("B", "REF"), ("B", "A1"), ("C1", "A1"),
             ("C2", "A1"), ("C2", "REF"), ("D1", "REF"), ("D2", "REF"), ("D1", "D2"), ("E", "REF"),
             ("D1", "R"), ("D2", "R"), ("D1", "D2"), ("E", "R"), ("R", "REF")]


# ---------------------------------------------------------------------------------------------- helpers
def detect_role():
    h = socket.gethostname().lower()
    if "vine" in h:
        return "vine"
    if "z790" in h:
        return "z790"
    return None


def role_arms(role, phase=None, take_vine_arms=False):
    plan = {p: list(a) for p, a in ROLE_ARMS[role].items()}
    if role == "z790" and take_vine_arms:
        plan[1] = plan.get(1, []) + [a for a in TAKE_VINE_ARMS if a not in plan.get(1, [])]
    if phase is None:
        return [a for p in sorted(plan) for a in plan[p]]
    return plan.get(int(phase), [])


def run_names(role, code):
    base = SLOTS[role][code]
    return [f"{MODEL}-{base + i}" for i in range(len(SEEDS))]


def run_done(run):
    return (os.path.exists(os.path.join(EXP_DIR, run, "hardware_summary.json"))
            and os.path.exists(os.path.join(MODEL_DIR, f"{run}.pth")))


def run_description(run):
    for name in ("hardware_summary.json", "hyperparameters.json"):
        p = os.path.join(EXP_DIR, run, name)
        if os.path.exists(p):
            try:
                with open(p) as f:
                    d = json.load(f)
                return (d.get("description") or d.get("config", {}).get("description") or "")
            except (OSError, ValueError):
                return ""
    return None


def foreign_run(run):
    """True if the slot already holds a run that the pipeline did not make (never overwrite it)."""
    d = run_description(run)
    return d is not None and not d.startswith("AUTO-")


def has_predictions(run, split):
    return os.path.exists(os.path.join(PRED_ROOT, run, f"{split}.npz"))


MIN_SHARE = 0.98        # a feature folder counts as ready when it covers this share of the split's videos


def _split_videos():
    with open("dataset_splits.json") as f:
        d = json.load(f)
    return sorted({v.replace(".npy", "").replace(".pt", "") for vs in d.values() for v in vs})


def data_ready(path):
    """A face / cue folder is ready when it is not being built (_INCOMPLETE), a cue folder has _names.json,
    and it holds <video>.npy for at least MIN_SHARE of the videos of dataset_splits.json (otherwise the
    loader would silently train on fewer videos than the reference)."""
    if not os.path.isdir(path):
        return False, "missing"
    if os.path.basename(path).startswith("cues_") and not os.path.exists(os.path.join(path, "_names.json")):
        return False, "no _names.json"
    if os.path.exists(os.path.join(path, "_INCOMPLETE")):
        return False, "build not finished"
    try:
        have = {e.name[:-4] for e in os.scandir(path) if e.name.endswith(".npy") and not e.name.startswith("_")}
        vids = _split_videos()
    except OSError as e:
        return False, f"unreadable ({e})"
    n = sum(1 for v in vids if v in have)
    if n < MIN_SHARE * len(vids):
        return False, f"only {n}/{len(vids)} split videos"
    return True, f"ok ({n}/{len(vids)} split videos)"


def state_dir(role):
    d = os.path.join(STATE_ROOT, role)
    os.makedirs(d, exist_ok=True)
    return d


def queue_path(role):
    return os.path.join(state_dir(role), "queue.json")


def _load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
    return default


def _save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def build_entry(code, spec, prefix, seed):
    """The queue entry exactly as queue_train_phrase.py builds it (defaults, stream switches, channel
    and vertex counts), plus seed / prefix / description and a forced Frame F1 selection."""
    import queue_train_phrase as q
    full = dict(q.MAMBA_DEFAULTS)
    full.update(json.loads(json.dumps(spec["cfg"])))          # deep copy
    if full.get("basename") in ("multistream_bilstm", "multistream_transformer", "multistream_bilstm_attn",
                                "multistream_fusion", "multistream_unet_rope"):
        full["use_face_keypoints"] = bool(full.get("use_stream_face", False))
        full["use_hamer_features"] = bool(full.get("use_stream_hamer", False))
        full["use_cue_features"] = bool(full.get("use_stream_cues", False))
    full["in_channels"] = q.calculate_in_channels(full)
    full["num_vertices"] = q.calculate_num_vertices(full)
    full["force_selection_metric"] = "frame_f1"
    full["seed"] = int(seed)
    full["description"] = f"AUTO-{code}: {spec['desc']} [seed={seed}]"
    full["prefix"] = f"{int(prefix):02d}"
    full["auto_arm"] = code
    return full


# ---------------------------------------------------------------------------------------------- queue
def _queue_lock(path):
    import contextlib

    @contextlib.contextmanager
    def lock():
        try:
            import fcntl
        except ImportError:
            yield
            return
        with open(path + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lk, fcntl.LOCK_UN)
    return lock()


def cmd_queue(args):
    specs = arm_specs()
    qpath = queue_path(args.role)
    att_path = os.path.join(state_dir(args.role), "attempts.json")
    added, skipped = [], []
    with _queue_lock(qpath):
        attempts = _load_json(att_path, {})
        queue = _load_json(qpath, [{"prefixes": {}}])
        if not queue or not isinstance(queue[0], dict) or "prefixes" not in queue[0]:
            queue = [{"prefixes": {}}]
        queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
        for code in role_arms(args.role, args.phase, args.take_vine_arms):
            spec = specs[code]
            missing = [f"{p} ({why})" for p in spec["needs"] for ok, why in [data_ready(p)] if not ok]
            if missing:
                skipped.append(f"{code}: data not ready: {', '.join(missing)}")
                continue
            for i, run in enumerate(run_names(args.role, code)):
                if run_done(run):
                    continue
                if foreign_run(run):
                    skipped.append(f"{run}: slot holds a run the pipeline did not make -- left alone")
                    continue
                if run in queued:
                    continue
                if attempts.get(run, 0) >= MAX_ATTEMPTS:
                    skipped.append(f"{run}: failed {attempts[run]} times -- see the failed log")
                    continue
                prefix = SLOTS[args.role][code] + i
                queue.append(build_entry(code, spec, prefix, SEEDS[i]))
                queue[0]["prefixes"].setdefault(MODEL, [])
                if prefix not in queue[0]["prefixes"][MODEL]:
                    queue[0]["prefixes"][MODEL].append(prefix)
                attempts[run] = attempts.get(run, 0) + 1
                added.append(run)
        _save_json(qpath, queue)
        _save_json(att_path, attempts)
    for s in skipped:
        print(f"  skipped  {s}")
    print(f"queued {len(added)} run(s) in {qpath}: {' '.join(added) if added else '-'}")
    print(f"queue now holds {len(queue) - 1} job(s)")
    return 0


def cmd_runs(args):
    runs = []
    for code in role_arms(args.role, args.phase, args.take_vine_arms):
        for run in run_names(args.role, code):
            if args.state == "done" and not run_done(run):
                continue
            if args.state == "todo" and run_done(run):
                continue
            runs.append(run)
    if args.format == "prefixes":
        print(" ".join(r.rsplit("-", 1)[1] for r in runs))
    else:
        print(" ".join(runs))
    return 0


def cmd_need_eval(args):
    """Finished runs of this role (and the reference runs, if their checkpoints exist here) that have no
    saved predictions for the split -> prefixes for evaluate_phrase.py."""
    runs = [r for c in role_arms(args.role, None, args.take_vine_arms) for r in run_names(args.role, c)]
    if args.with_reference:
        runs += REFERENCE_RUNS
    out = [r for r in runs if run_done(r) and not has_predictions(r, args.split)]
    print(" ".join(r.rsplit("-", 1)[1] for r in out))
    return 0


def cmd_status(args):
    specs = arm_specs()
    qpath = queue_path(args.role)
    queue = _load_json(qpath, [{}])
    queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
    attempts = _load_json(os.path.join(state_dir(args.role), "attempts.json"), {})
    lines = [f"# Unattended runs on {args.role} ({socket.gethostname()}), {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| arm | change | run | state | val pred | test pred |", "|---|---|---|---|---|---|"]
    for code in role_arms(args.role, None, args.take_vine_arms):
        for run in run_names(args.role, code):
            if run_done(run):
                st = "done"
            elif run in queued:
                st = "queued"
            elif foreign_run(run):
                st = "slot taken (not AUTO)"
            elif attempts.get(run, 0) >= MAX_ATTEMPTS:
                st = f"FAILED x{attempts[run]}"
            elif os.path.exists(os.path.join(EXP_DIR, run, "hyperparameters.json")):
                st = "started / interrupted"
            else:
                st = "not started"
            lines.append(f"| {code} | {specs[code]['desc'].replace('|', '/')} | {run} | {st} | "
                         f"{'yes' if has_predictions(run, 'val') else '-'} | "
                         f"{'yes' if has_predictions(run, 'test') else '-'} |")
    print("\n".join(lines))
    return 0


def cmd_show(args):
    specs = arm_specs()
    print(f"role {args.role} (expected host {HOSTNAMES[args.role]}, this host {socket.gethostname()})")
    for phase in sorted(ROLE_ARMS[args.role]) if not args.take_vine_arms else (1, 2):
        codes = role_arms(args.role, phase, args.take_vine_arms)
        if not codes:
            continue
        print(f"  phase {phase}:")
        for c in codes:
            rn = run_names(args.role, c)
            print(f"    {c:<3} {rn[0]}..{rn[-1].rsplit('-', 1)[1]}  {specs[c]['desc']}")
            for p in specs[c]["needs"]:
                ok, why = data_ready(p)
                print(f"          needs {p}: {why}")
    return 0


def main():
    os.chdir(REPO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("queue", "runs", "need-eval", "status", "show"):
        p = sub.add_parser(name)
        p.add_argument("--role", choices=sorted(ROLE_ARMS), default=detect_role())
        p.add_argument("--take-vine-arms", action="store_true",
                       help="z790 only: also train D1, D2, E (when vine-B660 cannot)")
        if name in ("queue", "runs"):
            p.add_argument("--phase", type=int, default=None)
        if name == "runs":
            p.add_argument("--state", choices=["all", "done", "todo"], default="all")
            p.add_argument("--format", choices=["runs", "prefixes"], default="runs")
        if name == "need-eval":
            p.add_argument("--split", choices=["val", "test"], required=True)
            p.add_argument("--with-reference", action="store_true", help="also the reference runs 491-493")
    args = ap.parse_args()
    if args.role is None:
        ap.error("cannot tell the role from the hostname -- pass --role z790 or --role vine")
    if args.cmd == "queue" and args.phase is None:
        ap.error("queue needs --phase")
    return {"queue": cmd_queue, "runs": cmd_runs, "need-eval": cmd_need_eval, "status": cmd_status,
            "show": cmd_show}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
