"""
preflight_z790.py -- run on z790 before leaving the early-fusion run alone (unattended/plan_z790.py).
Changes nothing except a 150-frame test extraction in a temp folder and, with --e2e, the evaluation of
run 491 on validation (rewrites that run's validation metrics with the same numbers).

Checks: environment / code / labels, kinematic, HaMeR, raw videos, face_landmarker.task, test extraction
(preflight.py), plus: the v3 face for every split video (and its length = the labels'), the reference runs
of z790, and every early-fusion arm built and run forward + backward on a random batch.

    python unattended/preflight_z790.py --e2e
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preflight as F  # noqa: E402  (changes into the repo root, sets up the paths)
import plan as P  # noqa: E402
import plan_z790 as Z  # noqa: E402

rec = F.rec


def check_early_fusion_code():
    for path, token in (("src/models.py", "early_fusion_dim"), ("src/model_factory.py", 'config.get("early_fusion")')):
        try:
            ok = token in open(path).read()
        except OSError:
            ok = False
        rec("OK" if ok else "FAIL", "code", f"{path}: early fusion option", "" if ok else "apply unattended_z790.patch")


def check_v3():
    import stream_build_utils as U
    vids = U.all_split_videos()
    missing, length = [], []
    for v in vids:
        fp = os.path.join(Z.FACE_V3, v + ".npy")
        if not os.path.exists(fp):
            missing.append(v)
            continue
        lab = os.path.join("processed_data/BIO_tags_phrase_v2", v + ".npy")
        if os.path.exists(lab) and F.npy_len(fp) != F.npy_len(lab):
            length.append(v)
    rec("OK" if not missing else "FAIL", "data", f"v3 face: {len(vids) - len(missing)}/{len(vids)} split videos"
        + (f" (missing e.g. {missing[:4]})" if missing else ""),
        "" if not missing else "EF / EF256 would train on fewer videos than 491-493")
    if length:
        rec("WARN", "data", f"{len(length)} v3 face files differ in length from the labels; the loader skips them "
            "for every face arm (as it did for 491-493)")


def check_sign_labels():
    ok, why = P.data_ready(Z.SIGN_LABELS)
    rec("OK" if ok else "FAIL", "data", f"sign labels {Z.SIGN_LABELS} (SH5 / SH4): {why}",
        "" if ok else "SH5 / SH4 would be skipped")


def check_references():
    for code, (m, ps, d) in Z.REFERENCE_GROUPS.items():
        runs = Z.run_names(code)
        have = [r for r in runs if P.run_done(r)]
        pred = [r for r in have if P.has_predictions(r, "val") and P.has_predictions(r, "test")]
        lvl = "OK" if len(have) == 3 else ("FAIL" if code == "REF" else "WARN")
        rec(lvl, "runs", f"{code} {m} {ps[0]}-{ps[-1]}: {len(have)}/3 here, {len(pred)}/3 with val + test predictions"
            + ("" if len(pred) == len(have) else " (the rest are evaluated by the pipeline)"),
            "" if len(have) == 3 else "git pull the checkpoints (saved_models_phrase/, experiments_phrase/)")


def check_models():
    try:
        import torch
        from src.model_factory import build_model_kwargs, call_model
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "models", f"cannot import torch / src.model_factory ({e})")
        return
    specs = Z.arm_specs()
    for code in Z.all_arms():
        e = P.build_entry(code, specs[code], Z.SLOTS[code], P.SEEDS[0])
        try:
            torch.manual_seed(0)
            cls, kw = build_model_kwargs(e, detected_hamer_dim=288)
            model = cls(**kw)
            model.train()
            B, T = 2, 64
            x = torch.randn(B, e["in_channels"], T, e["num_vertices"])
            out = call_model(model, e, x, hamer=torch.randn(B, 288, T), dinov2=None, cues=None)
            assert tuple(out.shape) == (B, 3, T), f"logits {tuple(out.shape)}"
            out.float().mean().backward()
            n = sum(p.numel() for p in model.parameters()) / 1e6
            rec("OK", "models", f"{code}: builds, forward + backward ok ({n:.2f}M parameters; proposed 7.80M)")
        except Exception as err:  # noqa: BLE001
            rec("FAIL", "models", f"{code}: {type(err).__name__}: {err}", "report this error; the arm would fail")


def check_e2e():
    if not P.run_done("multistream_bilstm-491"):
        rec("WARN", "e2e", "run 491 not here, end-to-end test skipped")
        return
    cmd = [sys.executable, "evaluate_phrase.py", "--model", "multistream_bilstm", "--prefixes", "491", "--split", "val"]
    print("          running: " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600)
    ok = r.returncode == 0 and "Skipped" not in r.stdout and "Frame F1" in r.stdout
    rec("OK" if ok else "FAIL", "e2e", "evaluate_phrase.py on 491 (v3 face, val): " + ("ok" if ok else "FAILED"),
        "" if ok else "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--no-extract-test", action="store_true")
    ap.add_argument("--with-v4", action="store_true",
                    help="the face re-extraction is planned: check mediapipe, raw videos, face_landmarker.task")
    args = ap.parse_args()
    import socket
    print(f"PREFLIGHT (z790: EF + SH4 replication{', + face re-extraction' if args.with_v4 else ''}) "
          f"on {socket.gethostname()}\n")
    F.check_env(need_mediapipe=args.with_v4)
    F.check_code()
    check_early_fusion_code()
    F.check_data(args.no_extract_test or not args.with_v4, need_video=args.with_v4)
    check_v3()
    check_sign_labels()
    check_references()
    check_models()
    if args.e2e:
        check_e2e()
    print("\nPLAN")
    Z.cmd_show(argparse.Namespace())
    todo = sum(1 for c in Z.all_arms() for r in Z.run_names(c) if not P.run_done(r))
    print(f"  {todo} runs to train, ~{2 * todo} GPU hours"
          + ("; the face re-extraction runs on the CPU meanwhile" if args.with_v4 else "; no face re-extraction"))
    fails = [r for r in F.RESULTS if r[0] == "FAIL"]
    warns = [r for r in F.RESULTS if r[0] == "WARN"]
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
