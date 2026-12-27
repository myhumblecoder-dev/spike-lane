#!/usr/bin/env python3
"""code_bench — compare local coder models on fixed briefs, scored by hand-written oracles.

  code_bench.py --models gemma4:26b,qwen3.8:27b-q4_K_M --n 5 [--briefs wordfreq,dupfind] [--out DIR]

One build per run (the first-build rate is the cleanest measure). A run counts as CORRECT only
if every oracle test passes: the model's own green suite is not proof (2026-12-17, 2026-12-27).
The oracle runs in the engine's own sandbox. Results append to <out>/results.jsonl, one line a run.

Bench builds are never delivered: the engine's licence record names the production model only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fulfil_code as FC  # noqa: E402

BRIEFS = HERE / "briefs"
SWAP_STOP_MB = 1024.0


def swap_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    try:
        return float(out.split("used = ")[1].split("M")[0])
    except (IndexError, ValueError):
        return -1.0


def oracle(brief: str, built: Path) -> dict:
    """Run the brief's hand-written tests against the delivered files, in the engine's sandbox."""
    dirs = FC.make_run_dirs()
    try:
        for f in built.iterdir():
            if f.is_file():
                shutil.copy(f, dirs.work / f.name)
        shutil.copy(BRIEFS / brief / "oracle_test.py", dirs.work / "oracle_test.py")
        run = FC.run_tests("python", dirs, "oracle_test.py")
        failed = sorted(set(FC._failed_tests(run.output)))
        return {"oracle_passed": run.passed, "oracle_failed": run.failed + run.errors, "oracle_ran": run.collected,
                "oracle_failures": [str(f)[:80] for f in failed][:12]}
    finally:
        shutil.rmtree(dirs.root, ignore_errors=True)


def one(model: str, brief: str, i: int, out: Path) -> dict:
    spec = json.loads((BRIEFS / brief / "spec.json").read_text())
    target = out / model.replace(":", "_").replace("/", "_") / brief / f"run-{i}"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    FC.MODEL = model                       # this process only
    swap0, t0 = swap_mb(), time.monotonic()
    res = FC.fulfil_code(spec, target, builds=1)
    row = {"model": model, "brief": brief, "run": i, "green": bool(res.get("ok")),
           "seconds": round(time.monotonic() - t0, 1), "swap_growth_mb": round(swap_mb() - swap0, 1),
           "error": (res.get("error") or "")[:200], "tests": res.get("tests")}
    row.update(oracle(brief, Path(res["dir"])) if res.get("ok") and res.get("dir") else
               {"oracle_passed": 0, "oracle_failed": 0, "oracle_ran": False, "oracle_failures": []})
    row["correct"] = bool(row["green"] and row["oracle_ran"] and row["oracle_failed"] == 0)
    return row


def summary(rows: list[dict]) -> str:
    lines = ["model | brief | runs | green | correct | median s | swap growth MB (max)", "--- | --- | --- | --- | --- | --- | ---"]
    keys = sorted({(r["model"], r["brief"]) for r in rows})
    for model, brief in keys + sorted({(r["model"], "ALL") for r in rows}):
        rs = [r for r in rows if r["model"] == model and brief in (r["brief"], "ALL")]
        secs = sorted(r["seconds"] for r in rs)
        lines.append(f"{model} | {brief} | {len(rs)} | {sum(r['green'] for r in rs)} | {sum(r['correct'] for r in rs)} | "
                     f"{secs[len(secs) // 2]:.0f} | {max(r['swap_growth_mb'] for r in rs):.0f}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--briefs", default=",".join(sorted(p.name for p in BRIEFS.iterdir() if p.is_dir())))
    ap.add_argument("--out", default=str(Path.home() / ".local/state/spike-lane/code-bench"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    # Models in the outer loop: each stays loaded for its runs, so no run pays for a 17 GB reload.
    for model in a.models.split(","):
        stop = False
        for i in range(1, a.n + 1):
            for brief in a.briefs.split(","):
                row = one(model, brief, i, out)
                rows.append(row)
                with (out / "results.jsonl").open("a") as f:
                    f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}) + "\n")
                print(json.dumps(row), flush=True)
                # 36 GB: a model that makes the machine swap is not a candidate, and the rest of
                # its runs would only measure the thrashing. Stop that model here.
                if row["swap_growth_mb"] > SWAP_STOP_MB:
                    print(json.dumps({"model": model, "stopped": f"swap grew {row['swap_growth_mb']:.0f} MB in one run"}), flush=True)
                    stop = True
                    break
            if stop:
                break
    print("\n" + summary(rows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
