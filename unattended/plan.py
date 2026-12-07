"""
plan.py -- what the unattended pipeline trains on vine-B660, under which run names. (z790 is not used.)

Single source of truth for unattended/run_all.sh, unattended/preflight.py, compare_new_arms.py and
signal_check.py. Every arm is the final-split proposed recipe (multistream_bilstm, B+H+Fc, window 512,
class weights [1, 1.1, 8.5], best epoch by validation Frame F1) plus ONE change; 3 seeds each.

vine-B660 has no v3 face (it was extracted on z790). So the face is re-extracted HERE with the same head-crop
procedure (extract_face_v4.py, which also saves blendshapes, transformation matrices, anchors and irises);
face_keypoints_normalized_v4 is the v3 face of this machine. Reference = R: the proposed recipe trained here on
that face. X = the z790 checkpoints 491-493 evaluated on this machine's face (no training): compare X's test
numbers with the z790 ones in claude/results_final_split.md to see whether the re-extraction matches v3.

  code  phase  change against the proposed model                                   data (built here)
  BH    0      no face stream (B+H): the face effect on this machine (R - BH)      none -> trains during the extraction
  R     1      nothing: the reference                                              face_keypoints_normalized_v4
  A1    1      + head stream from the rigid fit (cue stream, 7 ch.)                cues_head_v4
  B     1      frontalized face points + head stream                               face_keypoints_frontal_v4
  C2    1      proposed + separate head / blendshape encoders (GroupedCueBranch)   cues_head_blend_v4
  E     1      neutral-face-subtracted face points                                 face_keypoints_neutral_v4
  D1    1      face per articulator, multi-rate (eyes 0.34 s, mouth 0.66 s, brows 1.3 s)
  D2    1      face per articulator, all 0.34 s (control for D1)
  C1    1      B+H (no face points) + separate head / blendshape encoders           cues_head_blend_v4
  A0    1      + head stream v0 (eye-line pose, 9 ch.)                              cues_head_v0 (from the v4 points)
Phase-1 arms train in this order (most informative first), each with its 3 seeds.

Run names are FIXED (multistream_bilstm-<prefix>); a restart never renames, duplicates or retrains a run:
  R 700-702  D1 703-705  D2 706-708  E 709-711  A0 712-714  A1 715-717  B 718-720  C1 721-723  C2 724-726
  BH 727-729   X 791-793 (copies of 491-493 with the face folder switched; evaluation only)
(manual runs end at 496; a slot holding a run that is not an AUTO run is never touched.)

Commands (from the repo root):
  python unattended/plan.py show                         # the plan and the data it waits for
  python unattended/plan.py queue --phase 1              # add unfinished runs to the queue (idempotent)
  python unattended/plan.py make-aliases                 # X 791-793 (needs 491-493 + face_keypoints_normalized_v4)
  python unattended/plan.py need-eval --split test       # finished runs without saved predictions -> prefixes
  python unattended/plan.py status
"""
import argparse
import json
import os
import shutil
import socket
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
# every path below is relative to the repo root: run from there (main() changes into it)

ROLE = "vine"
HOSTNAME = "vine-B660"
MODEL = "multistream_bilstm"
SEEDS = (42, 123, 2024)
MAX_ATTEMPTS = 2                         # a run that failed twice is left alone (see the failed log)
EXP_DIR, MODEL_DIR = "experiments_phrase", "saved_models_phrase"
PRED_ROOT = os.path.join("evaluation_phrase", "predictions")
STATE_ROOT = os.path.join("unattended", "state")

# ---------------------------------------------------------------------------------------------- data
FACE_V4 = "processed_data/face_v4"                              # raw re-extraction
FACE_V4N = "processed_data/face_keypoints_normalized_v4"        # = the v3 face, re-extracted on this machine
NEUTRAL_V4 = "processed_data/face_keypoints_neutral_v4"
FRONTAL_V4 = "processed_data/face_keypoints_frontal_v4"
HEAD_V0 = "processed_data/cues_head_v0"
HEAD_V4 = "processed_data/cues_head_v4"
HEAD_BLEND_V4 = "processed_data/cues_head_blend_v4"

Z790_REFERENCE = [491, 492, 493]                                # final split, proposed, trained on z790
ALIAS_PREFIXES = [791, 792, 793]                                # X: those weights on this machine's face


# ---------------------------------------------------------------------------------------------- arms
def _cue(cue_dir, **extra):
    return {"use_stream_cues": True, "use_cue_features": True, "cue_dir": cue_dir, "cue_set": "file",
            "cue_proj_dim": 128, "cue_temporal_kernel": 9, **extra}


def arm_specs():
    """{code: {phase, desc, cfg, needs}} -- cfg is the queue entry before defaults / seed / prefix."""
    import queue_train_phrase as q            # arms and defaults of the manual queue (no prompts on import)
    ref = {**q._MS_BEST, "face_dir": FACE_V4N}
    groups = [["head_", 128], ["bs_", 128]]
    return {
        "BH": dict(phase=0, cfg={**q._MS_CUE_STUDY, "face_dir": FACE_V4N}, needs=[],
                   desc="B+H, no face stream (face effect on this machine = R - BH)"),
        "R": dict(phase=1, cfg=dict(ref), needs=[FACE_V4N],
                  desc="proposed B+H+Fc, face re-extracted on vine (head crop, as v3): reference"),
        "A1": dict(phase=1, cfg={**ref, **_cue(HEAD_V4)}, needs=[FACE_V4N, HEAD_V4],
                   desc="proposed + head stream (rigid fit on the v4 anchor points)"),
        "B": dict(phase=1, cfg={**ref, "face_dir": FRONTAL_V4, **_cue(HEAD_V4)}, needs=[FRONTAL_V4, HEAD_V4],
                  desc="frontalized face points (v4) + head stream"),
        "C2": dict(phase=1, cfg={**ref, **_cue(HEAD_BLEND_V4, cue_groups=groups)}, needs=[FACE_V4N, HEAD_BLEND_V4],
                   desc="proposed + separate head and blendshape encoders in the cue stream"),
        "E": dict(phase=1, cfg={**ref, "face_dir": NEUTRAL_V4}, needs=[NEUTRAL_V4],
                  desc="proposed, neutral-face-subtracted face points (video median face removed)"),
        "D1": dict(phase=1, cfg={**ref, "face_encoder": "regions",
                                 "face_region_dilations": {"eyes": 1, "mouth": 2, "brows": 4}},
                   needs=[FACE_V4N], desc="face per articulator, multi-rate (eyes 0.34 s, mouth 0.66 s, brows 1.3 s)"),
        "D2": dict(phase=1, cfg={**ref, "face_encoder": "regions",
                                 "face_region_dilations": {"eyes": 1, "mouth": 1, "brows": 1}},
                   needs=[FACE_V4N], desc="face per articulator, all 0.34 s (control for D1)"),
        "C1": dict(phase=1, cfg={**q._MS_CUE_STUDY, **_cue(HEAD_BLEND_V4, cue_groups=groups)},
                   needs=[HEAD_BLEND_V4],
                   desc="B+H + separate head and blendshape encoders in the cue stream (no face points)"),
        "A0": dict(phase=1, cfg={**ref, **_cue(HEAD_V0)}, needs=[FACE_V4N, HEAD_V0],
                   desc="proposed + head stream v0 (eye-line pose from the 83 face points)"),
    }


PHASES = {0: ["BH"], 1: ["R", "A1", "B", "C2", "E", "D1", "D2", "C1", "A0"]}
SLOTS = {"R": 700, "D1": 703, "D2": 706, "E": 709, "A0": 712, "A1": 715, "B": 718, "C1": 721, "C2": 724,
         "BH": 727}
ALIAS_CODE = "X"

# contrasts compare_new_arms.py reports (A minus B); R is the reference
CONTRASTS = [("R", "BH"), ("A1", "R"), ("B", "R"), ("B", "A1"), ("C2", "R"), ("C2", "A1"), ("C1", "A1"),
             ("C1", "BH"), ("E", "R"), ("D1", "R"), ("D2", "R"), ("D1", "D2"), ("A0", "R"), ("A1", "A0"),
             ("X", "R")]


# ---------------------------------------------------------------------------------------------- helpers
def all_arms(phase=None):
    if phase is None:
        return [a for p in sorted(PHASES) for a in PHASES[p]]
    return list(PHASES.get(int(phase), []))


def run_names(code):
    if code == ALIAS_CODE:
        return [f"{MODEL}-{p}" for p in ALIAS_PREFIXES]
    base = SLOTS[code]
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
        return False, "missing (built by the pipeline)"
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


def state_dir():
    d = os.path.join(STATE_ROOT, ROLE)
    os.makedirs(d, exist_ok=True)
    return d


def queue_path():
    return os.path.join(state_dir(), "queue.json")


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
    qpath = queue_path()
    att_path = os.path.join(state_dir(), "attempts.json")
    added, skipped = [], []
    with _queue_lock(qpath):
        attempts = _load_json(att_path, {})
        queue = _load_json(qpath, [{"prefixes": {}}])
        if not queue or not isinstance(queue[0], dict) or "prefixes" not in queue[0]:
            queue = [{"prefixes": {}}]
        queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
        for code in all_arms(args.phase):
            spec = specs[code]
            missing = [f"{p} ({why})" for p in spec["needs"] for ok, why in [data_ready(p)] if not ok]
            if missing:
                skipped.append(f"{code}: data not ready: {', '.join(missing)}")
                continue
            for i, run in enumerate(run_names(code)):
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
                prefix = SLOTS[code] + i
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


def cmd_make_aliases(args):
    """X: the z790 runs 491-493 as runs 791-793 whose config reads this machine's re-extracted face.
    Same weights (copied), same everything else; evaluation only. Idempotent."""
    ok, why = data_ready(FACE_V4N)
    if not ok:
        print(f"not yet: {FACE_V4N} {why}")
        return 0
    made = []
    for src_p, dst_p in zip(Z790_REFERENCE, ALIAS_PREFIXES):
        src, dst = f"{MODEL}-{src_p}", f"{MODEL}-{dst_p}"
        if run_done(dst):
            continue
        if foreign_run(dst):
            print(f"  {dst}: slot holds a run the pipeline did not make -- left alone")
            continue
        if not run_done(src):
            print(f"  {src}: checkpoint / summary not here (git pull) -- X{dst_p} skipped")
            continue
        os.makedirs(os.path.join(EXP_DIR, dst), exist_ok=True)
        for name in ("hyperparameters.json", "hardware_summary.json"):
            p = os.path.join(EXP_DIR, src, name)
            if not os.path.exists(p):
                continue
            with open(p) as f:
                d = json.load(f)
            cfg = d["config"] if name == "hardware_summary.json" and "config" in d else d
            seed = cfg.get("seed", "?")
            cfg["face_dir"] = FACE_V4N
            cfg["prefix"] = f"{dst_p}"
            cfg["description"] = (f"AUTO-X: run {src} (trained on z790) evaluated on the face re-extracted on "
                                  f"vine, no training [seed={seed}]")
            cfg["auto_arm"] = ALIAS_CODE
            cfg["alias_of"] = src
            if name == "hardware_summary.json":
                d["description"] = cfg["description"]
            _save_json(os.path.join(EXP_DIR, dst, name), d)
        shutil.copyfile(os.path.join(MODEL_DIR, f"{src}.pth"), os.path.join(MODEL_DIR, f"{dst}.pth"))
        made.append(dst)
    print(f"aliases made: {' '.join(made) if made else '-'}")
    return 0


def cmd_runs(args):
    runs = []
    for code in all_arms(args.phase):
        for run in run_names(code):
            if args.state == "done" and not run_done(run):
                continue
            if args.state == "todo" and run_done(run):
                continue
            runs.append(run)
    print(" ".join(r.rsplit("-", 1)[1] for r in runs) if args.format == "prefixes" else " ".join(runs))
    return 0


def cmd_need_eval(args):
    """Finished runs (arms + X) that have no saved predictions for the split -> prefixes for evaluate_phrase.py."""
    runs = [r for c in all_arms() for r in run_names(c)] + run_names(ALIAS_CODE)
    out = [r for r in runs if run_done(r) and not has_predictions(r, args.split)]
    print(" ".join(r.rsplit("-", 1)[1] for r in out))
    return 0


def cmd_status(args):
    specs = arm_specs()
    queue = _load_json(queue_path(), [{}])
    queued = {f"{j.get('basename')}-{j.get('prefix')}" for j in queue[1:]}
    attempts = _load_json(os.path.join(state_dir(), "attempts.json"), {})
    lines = [f"# Unattended runs on {socket.gethostname()}, {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| arm | change | run | state | val pred | test pred |", "|---|---|---|---|---|---|"]
    rows = [(c, specs[c]["desc"]) for c in all_arms()] + [(ALIAS_CODE, "491-493 (z790 weights) on vine's face, no training")]
    for code, desc in rows:
        for run in run_names(code):
            if run_done(run):
                st = "done" if code != ALIAS_CODE else "ready"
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
            lines.append(f"| {code} | {desc.replace('|', '/')} | {run} | {st} | "
                         f"{'yes' if has_predictions(run, 'val') else '-'} | "
                         f"{'yes' if has_predictions(run, 'test') else '-'} |")
    print("\n".join(lines))
    return 0


def cmd_show(args):
    specs = arm_specs()
    print(f"plan for {HOSTNAME} (this host: {socket.gethostname()})")
    for phase in sorted(PHASES):
        print(f"  phase {phase}" + (" (trains while the face is re-extracted)" if phase == 0 else
                                    " (after the re-extraction; in this order)") + ":")
        for c in PHASES[phase]:
            rn = run_names(c)
            print(f"    {c:<3} {rn[0]}..{rn[-1].rsplit('-', 1)[1]}  {specs[c]['desc']}")
            for p in specs[c]["needs"]:
                ok, why = data_ready(p)
                print(f"          needs {p}: {why}")
    print(f"  X   {run_names(ALIAS_CODE)[0]}..{ALIAS_PREFIXES[-1]}  copies of 491-493 evaluated on {FACE_V4N}")
    return 0


def main():
    os.chdir(REPO)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("queue", "runs", "need-eval", "status", "show", "make-aliases"):
        p = sub.add_parser(name)
        if name in ("queue", "runs"):
            p.add_argument("--phase", type=int, default=None)
        if name == "runs":
            p.add_argument("--state", choices=["all", "done", "todo"], default="all")
            p.add_argument("--format", choices=["runs", "prefixes"], default="runs")
        if name == "need-eval":
            p.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()
    if args.cmd == "queue" and args.phase is None:
        ap.error("queue needs --phase")
    return {"queue": cmd_queue, "runs": cmd_runs, "need-eval": cmd_need_eval, "status": cmd_status,
            "show": cmd_show, "make-aliases": cmd_make_aliases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
