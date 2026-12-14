"""
preflight.py -- run this on vine-B660 before leaving it alone. It changes nothing (except a scratch folder
for the model test, a 150-frame test extraction in a temp folder and, with --e2e, the evaluation of run 488
on validation, which rewrites that run's validation metrics with the same numbers).

Checks (unattended/plan.py):
  environment   python packages (mediapipe too), CUDA GPU and its free memory, other GPU processes, RAM, disk
  code          train_phrase.py / src/models.py / src/model_factory.py carry the unattended patch
  data          for every video of dataset_splits.json: phrase labels, kinematic features, HaMeR, the raw
                video (the face is re-extracted from it); face_landmarker.task; a 150-frame test extraction
  runs          checkpoints of 491-493 (for X) and of the old runs of the triage (+ their face folders)
  models        every arm is BUILT and run forward + backward on a random batch (CPU), with stand-in
                channel-name files for the cue folders that the pipeline builds later
  --e2e         evaluate_phrase.py on run 488 (B+H, final split), validation: data loading + inference
Writes unattended/state/vine/missing_files.txt (repo-relative paths) and prints READY / NOT READY.

    python unattended/preflight.py --e2e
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
def check_env(need_mediapipe=True):
    host = socket.gethostname()
    ok = "vine" in host.lower()
    rec("OK" if ok else "WARN", "host", f"hostname {host}",
        "" if ok else f"this plan is meant for {plan.HOSTNAME}; fine if this is the machine you want to use")
    rec("OK", "python", f"{sys.executable} ({sys.version.split()[0]})")
    for mod in ["numpy", "scipy", "sklearn", "cv2", "tqdm", "matplotlib", "seaborn", "mediapipe"]:
        try:
            m = importlib.import_module(mod)
            rec("OK", "python", f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            rec("FAIL" if (mod != "mediapipe" or need_mediapipe) else "WARN", "python",
                f"{mod} cannot be imported ({e})" + ("" if need_mediapipe or mod != "mediapipe"
                                                     else " -- not needed without the face re-extraction"),
                "activate the training environment (sign-env)"
                + ("; mediapipe is needed for the face re-extraction (pip install mediapipe)" if mod == "mediapipe" else ""))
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
        rec("OK", "ram", f"{mi['MemTotal'] / 1024 ** 2:.0f} GB total, {mi['MemAvailable'] / 1024 ** 2:.0f} GB "
            f"available, {os.cpu_count()} CPU threads")
    except Exception:  # noqa: BLE001
        pass
    need = 60
    free = shutil.disk_usage(REPO).free / 1e9
    rec("OK" if free > need else ("WARN" if free > need / 2 else "FAIL"), "disk",
        f"{free:.0f} GB free on the repo disk (plan: >= {need} GB; the re-extraction and the new face folders "
        "take roughly 25-40 GB for ~15 M frames)", "" if free > need else "free some space")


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
                              ("src/model_factory.py", "def resolve_cue_groups", "cue_groups (arms C1 / C2)"),
                              ("data_processing/make_v4_streams.py", "NORM_DIR", "vine version of the scripts"),
                              ("data_processing/make_head_stream_v0.py", "--from-v4", "vine version of the scripts")]:
        ok = has(path, token)
        rec("OK" if ok else "FAIL", "code", f"{path}: {what}", "" if ok else "apply unattended_vine.patch (git apply)")
    for p in ["data_processing/make_neutral_face.py", "data_processing/extract_face_v4.py",
              "data_processing/stream_build_utils.py", "data_processing/normalize_face_keypoints_v2.py",
              "triage_old_arms.py", "compare_new_arms.py", "signal_check.py"]:
        if not os.path.exists(p):
            rec("FAIL", "code", f"{p} missing", "apply unattended_vine.patch")


# ------------------------------------------------------------------------------------------- data
def npy_len(path):
    import numpy as np
    try:
        return int(np.load(path, mmap_mode="r").shape[0])
    except Exception:  # noqa: BLE001
        return None


def missing_list_path():
    return os.path.join(plan.state_dir(), "missing_files.txt")


def check_data(skip_extract_test, need_video=True):
    """need_video=False: no face re-extraction planned -- raw videos, face_landmarker.task and the test
    extraction are not checked (z790 replication with the v3 face)."""
    import stream_build_utils as U
    from extract_face_v4 import find_model, video_path
    splits = U.split_videos()
    sizes = {k: len(v) for k, v in splits.items()}
    final = sizes == {"train": 529, "val": 14, "test": 17}
    rec("OK" if final else "WARN", "data", f"dataset_splits.json: {sizes}",
        "" if final else "expected the final split 529 / 14 / 17 (git pull?)")
    missing = []
    for split, vids in splits.items():
        bad = {"labels": [], "kinematic": [], "hamer": [], "raw video": []}
        for v in vids:
            lab = os.path.join("processed_data/BIO_tags_phrase_v2", v + ".npy")
            if npy_len(lab) is None:
                bad["labels"].append(v)
                missing.append(lab)
            for key, p in (("kinematic", f"processed_data/kinematic_features/{v}.pt"),
                           ("hamer", f"processed_data/hamer_features/{v}_hamer.pt")):
                if not os.path.exists(p):
                    bad[key].append(v)
                    missing.append(p)
            if need_video and video_path(v) is None:
                bad["raw video"].append(v)
                missing.append(os.path.join(U.RAW_VIDEO_DIR, U.stem_of(v) + ".mp4"))
        n = len(vids)
        worst = max(len(x) for x in bad.values())
        msg = f"{split}: {n - worst}/{n} videos have every input" + "".join(
            f"; {k} missing for {len(x)}" + (f" ({', '.join(x[:4])}{', ...' if len(x) > 4 else ''})" if x else "")
            for k, x in bad.items() if x)
        lvl = "OK" if worst == 0 else ("WARN" if worst <= max(1, 0.06 * n) and split == "train" else "FAIL")
        rec(lvl, "data", msg, "" if worst == 0 else
            "the loader skips those videos for EVERY arm (R included), so the arms stay comparable with each "
            "other, but not with the z790 runs; list: " + missing_list_path())
    with open(missing_list_path(), "w") as f:
        f.write("\n".join(sorted(set(missing))) + ("\n" if missing else ""))
    if not need_video:
        return
    m = find_model("face_landmarker.task")
    rec("OK" if m else "FAIL", "data", f"face_landmarker.task: {m or 'not found'}",
        "" if m else "put the MediaPipe face landmarker model in the repo root (the one used for the face "
                     "extractions; https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                     "face_landmarker/float16/1/face_landmarker.task)")
    vids = U.all_split_videos()
    done = sum(1 for v in vids if os.path.exists(os.path.join(plan.FACE_V4, v + ".npy")))
    rec("OK", "data", f"face re-extraction progress: {done}/{len(vids)} videos")
    if m and not skip_extract_test:
        r = subprocess.run([sys.executable, "data_processing/extract_face_v4.py", "--check", "--workers", "1"],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=1800)
        out = (r.stdout + r.stderr).strip().splitlines()
        line = next((l for l in reversed(out) if l.startswith("CHECK")), out[-1] if out else "no output")
        rec("OK" if r.returncode == 0 else "FAIL", "data", f"test extraction (150 frames): {line}",
            "" if r.returncode == 0 else "the face re-extraction does not work here:\n" + "\n".join(out[-8:]))
    with open(missing_list_path(), "w") as f:
        f.write("\n".join(sorted(set(missing))) + ("\n" if missing else ""))


def check_runs():
    have = [p for p in plan.Z790_REFERENCE if plan.run_done(f"{plan.MODEL}-{p}")]
    rec("OK" if len(have) == 3 else "WARN", "runs", f"z790 checkpoints 491-493 here: {len(have)}/3 (for X)",
        "" if len(have) == 3 else "git pull (saved_models_phrase/, experiments_phrase/); without them X is skipped")
    import triage_old_arms as T
    absent, nodata = [], []
    total = sum(len(p) for _, p, _ in T.REFERENCES + T.ARMS)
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
    rec("OK" if not absent else "WARN", "triage", f"old runs with config + checkpoint: {total - len(absent)}/{total}"
        + (f"; absent: {absent}" if absent else ""), "" if not absent else "git pull; absent runs are skipped")
    rec("OK" if not nodata else "WARN", "triage", "face folders of the old runs" +
        (f" missing: {nodata}" if nodata else " present"), "" if not nodata else "those runs are skipped")


# ------------------------------------------------------------------------------------------- models
STANDIN_NAMES = {
    plan.HEAD_V0: lambda: __import__("make_head_stream_v0").NAMES,
    plan.HEAD_V4: lambda: __import__("make_v4_streams").HEAD_NAMES,
    plan.HEAD_BLEND_V4: lambda: __import__("make_v4_streams").HEAD_NAMES + [f"bs_x{i}" for i in range(51)],
}


def check_models():
    try:
        import torch
        from src.model_factory import build_model_kwargs, call_model
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "models", f"cannot import torch / src.model_factory ({e})")
        return
    specs = plan.arm_specs()
    tmp = tempfile.mkdtemp(prefix="preflight_cues_")
    try:
        for code in plan.all_arms():
            e = plan.build_entry(code, specs[code], plan.SLOTS[code], plan.SEEDS[0])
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
    run = f"{plan.MODEL}-488"
    if not plan.run_done(run):
        rec("WARN", "e2e", f"{run} is not here (git pull), end-to-end test skipped")
        return
    cmd = [sys.executable, "evaluate_phrase.py", "--model", plan.MODEL, "--prefixes", "488", "--split", "val"]
    print("          running: " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:])
    ok = r.returncode == 0 and "Skipped" not in r.stdout and "Frame F1" in r.stdout
    rec("OK" if ok else "FAIL", "e2e", f"evaluate_phrase.py on {run} (B+H, val): " + ("ok" if ok else "FAILED"),
        "" if ok else "the data or code is not ready:\n" + tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e2e", action="store_true", help="also evaluate run 488 on validation (1-3 min)")
    ap.add_argument("--no-models", action="store_true", help="skip the model build test")
    ap.add_argument("--no-extract-test", action="store_true", help="skip the 150-frame test extraction")
    args = ap.parse_args()
    print(f"PREFLIGHT on {socket.gethostname()}\n")
    check_env()
    check_code()
    check_data(args.no_extract_test)
    check_runs()
    if not args.no_models:
        check_models()
    if args.e2e:
        check_e2e()
    print("\nPLAN")
    plan.cmd_show(argparse.Namespace())
    todo = sum(1 for c in plan.all_arms() for r in plan.run_names(c) if not plan.run_done(r))
    print(f"  {todo} runs still to train, ~{2 * todo} GPU hours (about 2 h per run), plus the face re-extraction "
          "on the CPU (BH trains meanwhile)")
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
