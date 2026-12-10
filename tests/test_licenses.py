"""Commercial films: every engine declares its license, and a film made for sale never runs
an engine whose weights forbid commercial use (MMAudio is CC-BY-NC). Epic 14, slice 14.1."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import spike_animate as sa  # noqa: E402
from test_spike_animate import STORY, write_story  # noqa: E402


def test_registry_covers_every_engine_the_pipeline_runs():
    ran = set(re.findall(r'heavy\("(\w+)"', (ROOT / "spike_animate.py").read_text()))
    assert ran and ran <= set(sa.ENGINE_LICENSES), ran - set(sa.ENGINE_LICENSES)


def test_mmaudio_is_marked_non_commercial_and_the_rest_are_cleared():
    assert sa.ENGINE_LICENSES["sfx"].commercial is False
    assert "nc" in sa.ENGINE_LICENSES["sfx"].license.lower()
    for name in ("image", "video", "upscale", "voice", "music"):
        assert sa.ENGINE_LICENSES[name].commercial is True, name


def test_a_story_is_personal_unless_it_says_commercial(tmp_path):
    assert sa.load_story(write_story(tmp_path, STORY)).commercial is False
    assert sa.load_story(write_story(tmp_path, 'commercial = true\n' + STORY)).commercial is True


def _clip(story, shot):
    p = sa.shot_path(story, shot)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"not really a clip")   # only its digest is read before the engine runs
    return p


def test_a_commercial_film_never_runs_the_sound_effects_engine(tmp_path, monkeypatch):
    story = sa.load_story(write_story(tmp_path, 'commercial = true\n' + STORY))
    shot = story.shots[0]
    _clip(story, shot)
    ran = []
    monkeypatch.setattr(sa, "heavy", lambda name, *a, **k: ran.append(name))
    out = sa.sound_shot(story, shot, sa.Keys(tmp_path))
    assert "sfx" not in ran
    assert out.exists() and out.stat().st_size > 0
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                "csv=p=0", str(out)], capture_output=True, text=True).stdout)
    assert dur == pytest.approx(sa.shot_len(story, shot), abs=0.05)


def test_a_personal_film_still_gets_sound_effects(tmp_path, monkeypatch):
    story = sa.load_story(write_story(tmp_path, STORY))
    shot = story.shots[0]
    _clip(story, shot)
    ran = []
    monkeypatch.setattr(sa, "heavy", lambda name, *a, **k: ran.append(name))
    sa.sound_shot(story, shot, sa.Keys(tmp_path))
    assert ran == ["sfx"]


def test_the_engine_guard_refuses_a_non_commercial_engine_in_a_commercial_film(tmp_path):
    story = sa.load_story(write_story(tmp_path, 'commercial = true\n' + STORY))
    with pytest.raises(sa.StageError, match="non-commercial"):
        sa.require_engine(story, "sfx")
    sa.require_engine(story, "music")                      # cleared engines pass
    sa.require_engine(sa.load_story(write_story(tmp_path, STORY)), "sfx")   # personal films may use anything


def test_licenses_used_lists_only_the_engines_a_commercial_film_runs(tmp_path):
    story = sa.load_story(write_story(tmp_path, 'commercial = true\n' + STORY))
    used = sa.licenses_used(story)
    names = {u["engine"] for u in used}
    assert "sfx" not in names and {"image", "video", "music", "voice"} <= names
    assert all(u["commercial"] is True and u["license"] for u in used)
