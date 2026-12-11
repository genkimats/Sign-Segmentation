"""
preflight_vine2.py -- run on vine before leaving run 2 alone (unattended/plan_vine2.py). Changes nothing
except, with --e2e, the evaluation of run 791 (X) on validation (rewrites its validation metrics with the
same numbers).

Checks: environment, code (vine patch + early fusion), the v4 face, the sign labels (SH5 / SH4), the runs of
the first vine run (R, BH, X), the z790 runs of the size controls (in git), and every arm to train built and
run forward + backward on a random batch.

    python unattended/preflight_vine2.py --e2e
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preflight as F  # noqa: E402  (changes into the repo root, sets up the paths)
import plan as P  # noqa: E402
import plan_vine2 as V  # noqa: E402

rec = F.rec


def check_early_fusion_code():
    for path, token in (("src/models.py", "early_fusion_dim"), ("src/model_factory.py", 'config.get("early_fusion")')):
        try:
            ok = token in open(path).read()
        except OSError:
            ok = False
        rec("OK" if ok else "FAIL", "code", f"{path}: early fusion option", "" if ok else "git pull (z790 patch)")


def check_data():
    for path, who in ((V.FACE, "EF, EF256, SH5, SH4 and the aliases"), (V.SIGN_LABELS, "SH5 / SH4")):
        ok, why = P.data_ready(path)
        rec("OK" if ok else "FAIL", "data", f"{path} ({who}): {why}", "" if ok else f"{who} would be skipped")
    for p in ("processed_data/kinematic_features", "processed_data/hamer_features", "processed_data/BIO_tags_phrase_v2"):
        rec("OK" if os.path.isdir(p) else "FAIL", "data", f"{p}: {'here' if os.path.isdir(p) else 'MISSING'}")


def check_runs():
    for code, (m, ps, d) in V.REFERENCE_GROUPS.items():
        runs = V.run_names(code)
        have = [r for r in runs if P.run_done(r)]
        pred = [r for r in have if P.has_predictions(r, "val") and P.has_predictions(r, "test")]
        lvl = "OK" if len(have) == 3 else ("FAIL" if code in ("R", "X") else "WARN")
        rec(lvl, "runs", f"{code} {m}-{ps[0]}..{ps[-1]}: {len(have)}/3 here, {len(pred)}/3 with val + test predictions"
            + ("" if len(pred) == len(have) else " (the rest are evaluated by the pipeline)"),
            "" if len(have) == 3 else "git pull (saved_models_phrase/, experiments_phrase/)")
    for code, (m, srcs, dsts, d) in V.ALIAS_GROUPS.items():
        have = [p for p in srcs if P.run_done(f"{m}-{p}")]
        taken = [p for p in dsts if P.foreign_run(f"{m}-{p}")]
        rec("OK" if len(have) == 3 and not taken else "WARN", "runs",
            f"{code}: z790 {m}-{srcs[0]}..{srcs[-1]} {len(have)}/3 here"
            + (f"; alias slots {taken} hold other runs" if taken else ""),
            "" if len(have) == 3 else "git pull (saved_models_phrase/, experiments_phrase/)")
    for code in V.all_arms():
        taken = [r for r in V.run_names(code) if P.foreign_run(r)]
        if taken:
            rec("WARN", "runs", f"{code}: slots {taken} hold runs the pipeline did not make (left alone, not trained)")


def check_models():
    try:
        import torch
        from src.model_factory import build_model_kwargs, call_model
    except Exception as e:  # noqa: BLE001
        rec("FAIL", "models", f"cannot import torch / src.model_factory ({e})")
        return
    specs = V.arm_specs()
    for code in V.all_arms():
        e = P.build_entry(code, specs[code], V.SLOTS[code], P.SEEDS[0])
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
    run = "multistream_bilstm-791"
    if not P.run_done(run):
        rec("WARN", "e2e", f"{run} (X) not here, end-to-end test skipped")
        return
    cmd = [sys.executable, "evaluate_phrase.py", "--model", "multistream_bilstm", "--prefixes", "791", "--split", "val"]
    print("          running: " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=3600)
    ok = r.returncode == 0 and "Skipped" not in r.stdout and "Frame F1" in r.stdout
    rec("OK" if ok else "FAIL", "e2e", f"evaluate_phrase.py on {run} (v4 face, val): " + ("ok" if ok else "FAILED"),
        "" if ok else "\n".join((r.stdout + r.stderr).strip().splitlines()[-6:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e2e", action="store_true")
    args = ap.parse_args()
    import socket
    print(f"PREFLIGHT (run 2: z790 queue + size controls) on {socket.gethostname()}\n")
    F.check_env()
    F.check_code()
    check_early_fusion_code()
    check_data()
    check_runs()
    check_models()
    if args.e2e:
        check_e2e()
    print("\nPLAN")
    V.cmd_show(argparse.Namespace())
    todo = sum(1 for c in V.all_arms() for r in V.run_names(c) if not P.run_done(r))
    print(f"  {todo} runs to train, ~{2 * todo} GPU hours; then about 1-2 h of evaluation")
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
