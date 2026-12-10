"""spike-fulfil — make one gig's deliverable in the lane and print exactly one JSON result.

    spike-fulfil image --spec SPEC.json --out DIR

Spec (image): {"prompt": str, "n": 1-4, "seed"?: int, "width"?: 256-2048, "height"?: 256-2048}
Result: {"ok", "files": [{"path", "mime", "bytes", "seed"}], "summary", "engines", "machine_minutes"}
        or {"ok": false, "error"}.  Exit 0 ok, 1 the work failed, 2 a bad spec.

The gig runner (~/.openclaw/scripts/gig-runner) is the caller; everything it needs is on stdout,
everything human-readable goes to stderr. Epic 14.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from spike_animate import ENGINE_LICENSES  # noqa: E402

UPLOAD_LIMIT = 10 * 1024 * 1024   # BotGuild's per-file upload limit
MAX_VARIANTS = 4


class SpecError(ValueError):
    pass


def _engines(*names: str) -> list[dict]:
    return [{"engine": n, "license": ENGINE_LICENSES[n].license, "commercial": ENGINE_LICENSES[n].commercial,
             "weights": ENGINE_LICENSES[n].weights} for n in names]


def _image_spec(spec: dict) -> dict:
    prompt = spec.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise SpecError("spec needs a non-empty prompt")
    n = spec.get("n", 1)
    if not isinstance(n, int) or not 1 <= n <= MAX_VARIANTS:
        raise SpecError(f"n must be 1-{MAX_VARIANTS}")
    out = {"prompt": prompt.strip(), "n": n, "seed": spec.get("seed", random.randrange(1, 2**31 - MAX_VARIANTS))}
    if not isinstance(out["seed"], int):
        raise SpecError("seed must be an integer")
    for dim in ("width", "height"):
        if dim in spec:
            v = spec[dim]
            if not isinstance(v, int) or not 256 <= v <= 2048:
                raise SpecError(f"{dim} must be 256-2048")
            out[dim] = v
    return out


def fulfil_image(spec: dict, out: Path) -> dict:
    s = _image_spec(spec)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "SPIKE_LANE_WAIT": "forever"}
    files, t0 = [], time.monotonic()
    for i in range(s["n"]):
        seed = s["seed"] + i
        work = out / f".work-{seed}"
        shutil.rmtree(work, ignore_errors=True)
        extra = ["--seed", str(seed)] + [a for d in ("width", "height") if d in s for a in (f"--{d}", str(s[d]))]
        r = subprocess.run([str(HERE / "bin" / "spike-image"), s["prompt"], *extra], env={**env, "IMAGE_OUT": str(work)},
                           stdout=sys.stderr, stderr=sys.stderr)
        made = sorted(work.glob("*.png")) if work.exists() else []
        if r.returncode != 0 or not made:
            shutil.rmtree(work, ignore_errors=True)
            return {"ok": False, "error": f"image engine failed on variant {i + 1} (exit {r.returncode})"}
        final = out / f"image-{seed}.png"
        made[-1].replace(final)
        shutil.rmtree(work, ignore_errors=True)
        size = final.stat().st_size
        if size > UPLOAD_LIMIT:
            return {"ok": False, "error": f"{final.name} is {size} bytes, over the 10 MB upload limit"}
        files.append({"path": str(final), "mime": "image/png", "bytes": size, "seed": seed})
    return {"ok": True, "files": files, "engines": _engines("image"),
            "summary": f"{len(files)} image variant(s), seeds {files[0]['seed']}-{files[-1]['seed']}, "
                       "made locally with Z-Image Turbo (Apache-2.0).",
            "machine_minutes": round((time.monotonic() - t0) / 60, 2)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="spike-fulfil", description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["image"])
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        spec = json.loads(a.spec.read_text())
        if not isinstance(spec, dict):
            raise SpecError("spec must be a JSON object")
        res = fulfil_image(spec, a.out)
        rc = 0 if res["ok"] else 1
    except (SpecError, json.JSONDecodeError, OSError) as e:
        res, rc = {"ok": False, "error": str(e)}, 2
    print(json.dumps(res), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
