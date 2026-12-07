"""
preflight.py -- run this on BOTH machines before leaving them alone. It changes nothing (except a scratch
folder for the model test and, with --e2e, the evaluation of run 491 on validation).

Checks, for the role's part of unattended/plan.py:
  environment   python packages, CUDA GPU and its free memory, other processes on the GPU, RAM, disk
  code          train_phrase.py / src/models.py / src/model_factory.py carry the unattended patch
  data          for every video of dataset_splits.json: phrase labels, kinematic features, HaMeR, v3 face
                (and that its frame count equals the labels'); z790 also the v3 crop files (head stream v0),
                the raw videos and face_landmarker.task (v4 re-extraction)
  runs          checkpoints of the reference 491-493; vine: the old runs of the triage
  models        every arm of the role is BUILT and run forward + backward on a random batch (CPU), with
                stand-in channel-name files for cue folders that do not exist yet
  --e2e         evaluate_phrase.py on run 491, validation split (data loading + inference end to end)
Writes unattended/state/<role>/missing_files.txt (repo-relative paths, for rsync --files-from) and prints
READY / NOT READY with what to do.

    python unattended/preflight.py --role z790 --e2e
    python unattended/preflight.py --role vine --take-vine-arms   # (flag only matters for z790)
"""
import argparse
import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "unattended"))
sys.path.insert(0, os.path.join(REPO, "data_processing"))
os.chdir(REPO)
import plan  # noqa: E402

RESULTS = []          # (level, area, message, fix)


def rec(level, area, msg, fix=""):
    RESULTS.append((level, area, msg, fix))
    mark = {"OK": "  ok ", "WARN": "WARN ", "FAIL": "FAIL "}[level]
    print(f"[{mark}] {area:<8} {msg}" + (f"\n          -> {fix}" if fix else ""), flush=True)


# ------------------------------------------------------------------------------------------- environment
def check_env(role):
    host = socket.gethostname()
    exp = plan.HOSTNAMES[role]
    rec("OK" if exp.lower() in host.lower() else "WARN", "host", f"hostname {host}, role {role}",
        "" if exp.lower() in host.lower() else f"role {role} is meant for {exp}; continue only if that is intended")
    rec("OK", "python", f"{sys.executable} ({sys.version.split()[0]})")
    for mod in ["numpy", "scipy", "sklearn", "cv2", "tqdm", "matplotlib", "seaborn"] + (["mediapipe"] if role == "z790" else []):
        try:
            m = importlib.import_module(mod)
            rec("OK", "python", f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            rec("FAIL", "python", f"{mod} cannot be imported ({e})", "activate the training environment (sign-env)")
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            rec("OK" if free > 6e9 else "WARN", "gpu", f"{torch.cuda.get_device_name(0)}: {free / 1e9:.1f} of "
                f"{total / 1e9:.1f} GB free (torch {torch.__version__})",
                "" if free > 6e9 else "something else is using the GPU -- stop it before starting")
        else:
            rec("FAIL", "gpu", f"torch {torch.__version__} sees no CUDA GPU", "check the driver / environment")
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "python", f"torch cannot be imported ({e})", "activate the training environment (sign-env)")
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        others = [l for l in out.splitlines() if l.strip() and str(os.getpid()) not in l]
        rec("WARN" if others else "OK", "gpu", f"other GPU processes: {others if others else 'none'}",
            "finish or stop them first (the queue trains one run at a time)" if others else "")
    except Exception:  # noqa: BLE001
        rec("WARN", "gpu", "nvidia-smi not available (cannot list GPU processes)")
    try:
        with open("/proc/meminfo") as f:
            mi = {l.split(":")[0]: int(l.split()[1]) for l in f}
        rec("OK", "ram", f"{mi['MemTotal'] / 1024 ** 2:.0f} GB total, {mi['MemAvailable'] / 1024 ** 2:.0f} GB available")
    except Exception:  # noqa: BLE001
        pass
    need = 60 if role == "z790" else 10
    free = shutil.disk_usage(REPO).free / 1e9
    rec("OK" if free > need else ("WARN" if free > need / 2 else "FAIL"), "disk",
        f"{free:.0f} GB free on the repo disk (plan: >= {need} GB"
        + ("; the v4 re-extraction writes ~0.7 KB per frame)" if role == "z790" else ")"),
        "" if free > need else "free some space")


def check_code():
    def has(path, token):
        try:
            with open(path) as f:
                return token in f.read()
        except OSError:
            return False
    for path, token, what in [("train_phrase.py", "--selection-metric", "non-interactive training"),
                              ("train_phrase.py", "--keep-going", "keep-going on failed jobs"),
                              ("src/models.py", "class GroupedCueBranch", "cue_groups (arms C1 / C2)"),
                              ("src/model_factory.py", "def resolve_cue_groups", "cue_groups (arms C1 / C2)")]:
        ok = has(path, token)
        rec("OK" if ok else "FAIL", "code", f"{path}: {what}", "" if ok else "apply unattended.patch (git apply)")
    for p in ["data_processing/make_head_stream_v0.py", "data_processing/make_neutral_face.py",
              "data_processing/extract_face_v4.py", "data_processing/make_v4_streams.py",
              "data_processing/stream_build_utils.py", "triage_old_arms.py", "compare_new_arms.py", "signal_check.py"]:
        if not os.path.exists(p):
            rec("FAIL", "code", f"{p} missing", "apply unattended.patch")


# ------------------------------------------------------------------------------------------- data
def npy_len(path):
    import numpy as np
    try:
        return int(np.load(path, mmap_mode="r").shape[0])
    except Exception:  # noqa: BLE001
        return None


def check_data(role, take_vine):
    import stream_build_utils as U
    splits = U.split_videos()
    sizes = {k: len(v) for k, v in splits.items()}
    rec("OK" if sizes == {"train": 529, "val": 14, "test": 17} else "WARN", "data",
        f"dataset_splits.json: {sizes}",
        "" if sizes == {"train": 529, "val": 14, "test": 17} else "expected the final split 529 / 14 / 17")
    arms = plan.role_arms(role, None, take_vine)
    need_v3 = any(plan.FACE_V3 in plan.arm_specs()[a]["needs"] or a in ("E",) for a in arms)
    missing = []
    for split, vids in splits.items():
        bad = {"labels": [], "kinematic": [], "hamer": [], "face_v3": [], "face_v3_length": []}
        for v in vids:
            lab = os.path.join("processed_data/BIO_tags_phrase_v2", v + ".npy")
            T = npy_len(lab) if os.path.exists(lab) else None
            if T is None:
                bad["labels"].append(v)
                missing.append(lab)
            for key, p in (("kinematic", f"processed_data/kinematic_features/{v}.pt"),
                           ("hamer", f"processed_data/hamer_features/{v}_hamer.pt")):
                if not os.path.exists(p):
                    bad[key].append(v)
                    missing.append(p)
            if need_v3:
                fp = os.path.join(plan.FACE_V3, v + ".npy")
                if not os.path.exists(fp):
                    bad["face_v3"].append(v)
                    missing += [fp, os.path.join(plan.FACE_V3, "_detection", v + ".npy")]
                elif T is not None and npy_len(fp) != T:
                    bad["face_v3_length"].append(v)
        n = len(vids)
        worst = max(len(x) for k, x in bad.items() if k != "face_v3_length")
        msg = (f"{split}: {n - worst}/{n} videos have every input"
               + "".join(f"; {k} missing for {len(x)}" for k, x in bad.items() if x and k != "face_v3_length"))
        if bad["face_v3_length"]:
            msg += (f"; {len(bad['face_v3_length'])} v3 face files differ in length from the labels (the loader skips "
                    "them, for the reference too -- same videos either way)")
        rec("OK" if worst == 0 else "FAIL", "data", msg,
            "" if worst == 0 else f"copy the missing files from the other machine (list: {missing_list_path(role)})")
    if role == "z790":
        vids = U.all_split_videos()
        crop = [v for v in vids if U.find_file(plan.CROP_V3, v) is None]
        rec("OK" if not crop else "WARN", "data", f"v3 crop files (head stream v0): {len(vids) - len(crop)}/{len(vids)}",
            "" if not crop else "arm A0 trains on fewer videos than the reference; copy processed_data/face_keypoints_crop")
        from extract_face_v4 import find_model, video_path
        vid_missing = [v for v in vids if video_path(v) is None]
        rec("OK" if not vid_missing else ("WARN" if len(vid_missing) < len(vids) else "FAIL"), "data",
            f"raw videos for the v4 re-extraction: {len(vids) - len(vid_missing)}/{len(vids)}",
            "" if not vid_missing else "without them the v4 arms (A1, B, C1, C2) lose those videos")
        m = find_model("face_landmarker.task")
        rec("OK" if m else "FAIL", "data", f"face_landmarker.task: {m or 'not found'}",
            "" if m else "put the MediaPipe face landmarker model (used for v3) in the repo root")
        done = sum(1 for v in vids if os.path.exists(os.path.join(plan.FACE_V4, v + ".npy")))
        rec("OK", "data", f"v4 re-extraction progress: {done}/{len(vids)} videos")
    os.makedirs(plan.state_dir(role), exist_ok=True)
    with open(missing_list_path(role), "w") as f:
        f.write("\n".join(sorted(set(missing))) + ("\n" if missing else ""))


def missing_list_path(role):
    return os.path.join(plan.STATE_ROOT, role, "missing_files.txt")


def check_runs(role):
    have = [r for r in plan.REFERENCE_RUNS if plan.run_done(r)]
    lvl = "OK" if len(have) == 3 else ("FAIL" if role == "z790" else "WARN")
    rec(lvl, "runs", f"reference runs 491-493 here: {len(have)}/3",
        "" if len(have) == 3 else "git pull the checkpoints (saved_models_phrase/, experiments_phrase/)"
        + ("" if role == "z790" else "; vine compares against its own reference R anyway"))
    if role == "vine":
        import triage_old_arms as T
        absent, nodata = [], []
        for _, prefixes, _ in T.REFERENCES + T.ARMS:
            for p in prefixes:
                run = f"{T.M}-{p}"
                hp = os.path.join(plan.EXP_DIR, run, "hyperparameters.json")
                if not (os.path.exists(hp) and os.path.exists(os.path.join(plan.MODEL_DIR, run + ".pth"))):
                    absent.append(run)
                    continue
                with open(hp) as f:
                    cfg = json.load(f)
                fd = cfg.get("face_dir")
                if cfg.get("use_face_keypoints") and fd and not os.path.isdir(fd):
                    nodata.append(f"{run} ({fd})")
        rec("OK" if not absent else "WARN", "triage", f"old runs with config + checkpoint: "
            f"{sum(len(p) for _, p, _ in T.REFERENCES + T.ARMS) - len(absent)}"
            f"/{sum(len(p) for _, p, _ in T.REFERENCES + T.ARMS)}" + (f"; absent: {absent}" if absent else ""),
            "" if not absent else "git pull (the old checkpoints are in the repo); absent runs are skipped")
        rec("OK" if not nodata else "WARN", "triage", "face folders of the old runs" +
            (f" missing: {nodata}" if nodata else " present"), "" if not nodata else "those runs are skipped")


# ------------------------------------------------------------------------------------------- models
STANDIN_NAMES = {
    plan.HEAD_V0: lambda: __import__("make_head_stream_v0").NAMES,
    plan.HEAD_V4: lambda: __import__("make_v4_streams").HEAD_NAMES,
    plan.HEAD_BLEND_V4: lambda: __import__("make_v4_streams").HEAD_NAMES + [f"bs_x{i}" for i in range(51)],
}


def check_models(role, take_vine):
    try:
        import torch
        from src.model_factory import build_model_kwargs, call_model
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "models", f"cannot import torch / src.model_factory ({e})")
        return
    specs = plan.arm_specs()
    tmp = tempfile.mkdtemp(prefix="preflight_cues_")
    try:
        for code in plan.role_arms(role, None, take_vine):
            e = plan.build_entry(code, specs[code], plan.SLOTS[role][code], plan.SEEDS[0])
            cd = e.get("cue_dir")
            if e.get("use_cue_features") and not os.path.exists(os.path.join(cd, "_names.json")):
                sd = os.path.join(tmp, code)
                os.makedirs(sd, exist_ok=True)
                with open(os.path.join(sd, "_names.json"), "w") as f:
                    json.dump(STANDIN_NAMES[cd](), f)
                e["cue_dir"] = sd
            try:
                torch.manual_seed(0)
                cls, kw = build_model_kwargs(e, detected_hamer_dim=288)
                model = cls(**kw)
                model.train()
                B, T = 2, 64
                x = torch.randn(B, e["in_channels"], T, e["num_vertices"])
                h = torch.randn(B, 288, T)
                c = torch.randn(B, kw.get("cue_dim", 1), T) if e.get("use_cue_features") else None
                out = call_model(model, e, x, hamer=h, dinov2=None, cues=c)
                assert tuple(out.shape) == (B, 3, T), f"logits {tuple(out.shape)}"
                out.float().mean().backward()
                n = sum(p.numel() for p in model.parameters()) / 1e6
                rec("OK", "models", f"{code}: builds, forward + backward ok ({n:.2f}M parameters)")
            except Exception as err:  # noqa: BLE001
                rec("FAIL", "models", f"{code}: {type(err).__name__}: {err}", "report this error; the arm would fail")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_e2e():
    if not plan.run_done("multistream_bilstm-491"):
        rec("WARN", "e2e", "run 491 is not here, end-to-end test skipped")
        return
    cmd = [sys.executable, "evaluate_phrase.py", "--model", "multistream_bilstm", "--prefixes", "491",
           "--split", "val"]
    print("          running: " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
    ok = r.returncode == 0 and "Skipped" not in r.stdout and "Frame F1" in r.stdout
    rec("OK" if ok else "FAIL", "e2e", "evaluate_phrase.py on 491 (val): " + ("ok" if ok else "FAILED"),
        "" if ok else "see the output below; the data or code is not ready\n" + tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["z790", "vine"], default=plan.detect_role())
    ap.add_argument("--take-vine-arms", action="store_true")
    ap.add_argument("--e2e", action="store_true", help="also evaluate run 491 on validation (1-3 min)")
    ap.add_argument("--no-models", action="store_true", help="skip the model build test")
    args = ap.parse_args()
    if args.role is None:
        ap.error("cannot tell the role from the hostname: pass --role z790 or --role vine")
    print(f"PREFLIGHT {args.role} on {socket.gethostname()}\n")
    check_env(args.role)
    check_code()
    check_data(args.role, args.take_vine_arms)
    check_runs(args.role)
    if not args.no_models:
        check_models(args.role, args.take_vine_arms)
    if args.e2e:
        check_e2e()
    print("\nPLAN")
    plan.cmd_show(argparse.Namespace(role=args.role, take_vine_arms=args.take_vine_arms))
    n_runs = sum(len(plan.run_names(args.role, c)) for c in plan.role_arms(args.role, None, args.take_vine_arms))
    todo = sum(1 for c in plan.role_arms(args.role, None, args.take_vine_arms)
               for r in plan.run_names(args.role, c) if not plan.run_done(r))
    print(f"  {todo} of {n_runs} runs still to train, ~{2 * todo} GPU hours (about 2 h per run)"
          + ("; the v4 re-extraction runs on the CPU at the same time" if args.role == "z790" else ""))
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    warns = [r for r in RESULTS if r[0] == "WARN"]
    print()
    if fails:
        print(f"NOT READY: {len(fails)} problem(s):")
        for _, area, msg, fix in fails:
            print(f"  - [{area}] {msg}" + (f"  -> {fix.splitlines()[0]}" if fix else ""))
    else:
        print("READY" + (f" ({len(warns)} warning(s) above)" if warns else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
