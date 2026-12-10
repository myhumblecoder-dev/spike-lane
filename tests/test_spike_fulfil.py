"""spike-fulfil: the one command a gig runner calls. It takes a gig spec (JSON), makes the
deliverable inside the lane, and prints exactly one JSON result on stdout. Epic 14, slice 14.2.
The image generator is a stand-in executable (the real one loads ~10 GB of weights)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FULFIL = ROOT / "bin" / "spike-fulfil"
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64

# Writes a PNG to --output (its size in bytes from $FAKE_BYTES) and records the seed it got.
FAKE_GEN = """#!/bin/sh
out=""; seed=""
while [ $# -gt 0 ]; do
  case "$1" in --output) out=$2; shift;; --seed) seed=$2; shift;; esac; shift
done
[ -n "$FAKE_FAIL" ] && { echo "out of luck" >&2; exit 3; }
python3 - "$out" "${FAKE_BYTES:-72}" <<'EOF'
import sys
sig = b"\\x89PNG\\r\\n\\x1a\\n"
open(sys.argv[1], "wb").write(sig + b"\\0" * (int(sys.argv[2]) - len(sig)))
EOF
echo "$seed" >> "$FAKE_SEEDS"
"""


@pytest.fixture
def env(tmp_path):
    gen = tmp_path / "bin" / "mflux-generate-z-image-turbo"
    gen.parent.mkdir()
    gen.write_text(FAKE_GEN)
    gen.chmod(0o755)
    e = os.environ.copy()
    e.update(SPIKE_LANE_DIR=str(tmp_path / "lane"), IMAGE_MODEL=str(tmp_path / "zi-q8"),
             FAKE_SEEDS=str(tmp_path / "seeds"), PATH=f"{gen.parent}:/opt/homebrew/bin:/usr/bin:/bin")
    return tmp_path, e


def run(env, spec: dict, *extra):
    tmp, e = env
    spec_file = tmp / "spec.json"
    spec_file.write_text(json.dumps(spec))
    r = subprocess.run([str(FULFIL), "image", "--spec", str(spec_file), "--out", str(tmp / "deliver"), *extra],
                       capture_output=True, text=True, env=e, timeout=60)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert len(lines) == 1, f"stdout must be exactly one JSON line, got: {r.stdout!r} / stderr {r.stderr[-400:]!r}"
    return r.returncode, json.loads(lines[0])


def test_makes_n_variants_with_distinct_seeds_and_reports_them(env):
    rc, res = run(env, {"prompt": "a red fox in snow, storybook style", "n": 3, "seed": 100})
    assert rc == 0 and res["ok"] is True
    assert len(res["files"]) == 3
    for f in res["files"]:
        p = Path(f["path"])
        assert p.exists() and p.read_bytes().startswith(b"\x89PNG")
        assert f["mime"] == "image/png" and f["bytes"] == p.stat().st_size
    assert sorted(f["seed"] for f in res["files"]) == [100, 101, 102]
    assert sorted(int(s) for s in (env[0] / "seeds").read_text().split()) == [100, 101, 102]
    assert all(Path(f["path"]).parent == env[0] / "deliver" for f in res["files"])
    assert len({f["path"] for f in res["files"]}) == 3


def test_reports_the_engine_license_and_machine_time(env):
    _, res = run(env, {"prompt": "a lighthouse at dusk", "n": 1})
    assert res["engines"] == [{"engine": "image", "license": "apache-2.0", "commercial": True,
                               "weights": res["engines"][0]["weights"]}]
    assert "Z-Image" in res["engines"][0]["weights"]
    assert isinstance(res["machine_minutes"], (int, float)) and res["machine_minutes"] >= 0
    assert res["summary"]


def test_passes_size_through_to_the_generator(env):
    tmp, e = env
    args_log = tmp / "bin" / "mflux-generate-z-image-turbo"
    args_log.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$FAKE_ARGS\"\n"
                        "while [ $# -gt 0 ]; do [ \"$1\" = --output ] && printf '\\211PNG\\r\\n\\032\\n' > \"$2\"; shift; done\n")
    e["FAKE_ARGS"] = str(tmp / "args")
    rc, res = run(env, {"prompt": "x", "n": 1, "width": 1280, "height": 768})
    args = (tmp / "args").read_text().split("\n")
    assert rc == 0 and args[args.index("--width") + 1] == "1280" and args[args.index("--height") + 1] == "768"


@pytest.mark.parametrize("spec, why", [
    ({"n": 1}, "prompt"),
    ({"prompt": "x", "n": 0}, "n"),
    ({"prompt": "x", "n": 5}, "n"),
    ({"prompt": "x", "n": 1, "width": 4096}, "width"),
])
def test_refuses_a_bad_spec_before_running_anything(env, spec, why):
    rc, res = run(env, spec)
    assert rc == 2 and res["ok"] is False and why in res["error"]
    assert not (env[0] / "seeds").exists()


def test_a_generator_failure_is_reported_not_raised(env):
    env[1]["FAKE_FAIL"] = "1"
    rc, res = run(env, {"prompt": "x", "n": 1})
    assert rc == 1 and res["ok"] is False and "image" in res["error"]


def test_refuses_a_deliverable_over_the_marketplace_upload_limit(env):
    env[1]["FAKE_BYTES"] = str(10 * 1024 * 1024 + 1)
    rc, res = run(env, {"prompt": "x", "n": 1})
    assert rc == 1 and res["ok"] is False and "10 MB" in res["error"]
