"""score_rank.py on real synthetic audio (its own venv's librosa) — no fakes."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import spike_animate as sa  # noqa: E402

PY = Path(sa._venv("MMAUDIO_HOME", "MMAudio"))
pytestmark = pytest.mark.skipif(not PY.exists(), reason="score_rank's venv is not installed")


def tone(path: Path, audible: float, total: float, gain_db: float = 0) -> Path:
    """A beat-ish tone that plays for `audible` seconds, then silence to `total` (how ACE-Step's takes end early)."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={audible}:beep_factor=4", "-af",
                    f"volume={gain_db}dB,apad=whole_dur={total}", "-ar", "48000", str(path)], check=True)
    return path


def rank(tmp: Path, takes: list[Path], total: float, arc: list[float]) -> list[dict]:
    n = len(arc)
    spec = tmp / "spec.json"
    spec.write_text(json.dumps({"shot_len": total / n, "starts": [i * total / n for i in range(n)],
                                "total": total, "arc": arc, "hit": total * 0.6, "bpm": 120}))
    out = tmp / "rank.json"
    subprocess.run([str(PY), str(ROOT / "engines" / "score_rank.py"), str(spec), str(out), *map(str, takes)],
                   check=True, capture_output=True, text=True)
    return json.loads(out.read_text())


def test_a_take_that_goes_silent_before_the_film_ends_loses_to_one_that_covers_it(tmp_path):
    # the arc falls on the last shot, so a take that dies there "follows the story" better —
    # the 2026-12-10 Robo Bakery ad ended its brand line in silence exactly this way
    total, arc = 9.3, [0.6, 1.0, 0.2]
    short = tone(tmp_path / "take-short.wav", audible=6.0, total=10.5)
    full = tone(tmp_path / "take-full.wav", audible=10.5, total=10.5)
    rows = rank(tmp_path, [short, full], total, arc)
    assert Path(rows[0]["take"]).name == "take-full.wav"
    by = {Path(r["take"]).name: r for r in rows}
    assert by["take-full.wav"]["covers"] >= 0.99 and by["take-short.wav"]["covers"] < 0.7
