"""spike-fulfil video: a headless commercial ad film from a brief, delivered as one zip under
BotGuild's 10 MB upload limit (it accepts application/zip, not video). Epic 14, slice 14.9.

spike-animate is replaced by a stand-in executable (the real pipeline runs ~40 GB of models for
tens of minutes): it drafts a real story.toml, records every call, and its `film` step makes a
real, deliberately oversized 1280x720 film with ffmpeg. Everything after that (the commercial
story, the size-targeted encode, the zip, the JSON result) is the real code."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import spike_animate as sa  # noqa: E402
import spike_fulfil as sf  # noqa: E402
from test_spike_animate_new import draft  # noqa: E402

FULFIL = ROOT / "bin" / "spike-fulfil"
BRIEF = ("A 12-second upbeat ad for a friendly robot bakery: the robot pulls golden croissants from an oven, "
         "waves at the camera; voice-over says 'Fresh from the circuit, Robo Bakery.'")

FAKE_ANIMATE = f"""#!{sys.executable}
import json, os, subprocess, sys
sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(ROOT / "tests")!r})
import spike_animate as sa
from test_spike_animate_new import draft
cmd, rest = sys.argv[1], sys.argv[2:]
rec = {{"cmd": cmd, "args": rest}}
if cmd != "new":
    rec["story"] = open(rest[0]).read()
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(rec) + "\\n")
if os.environ.get("FAKE_FAIL") == cmd:
    print("the engine fell over", file=sys.stderr); sys.exit(1)
if cmd == "new":
    os.makedirs(rest[0], exist_ok=True)
    text = sa.draft_to_toml(draft(), idea=rest[1])
    inv = os.path.join(os.path.dirname(os.environ["FAKE_LOG"]), "invent-left")
    left = int(open(inv).read()) if os.path.exists(inv) else int(os.environ.get("FAKE_INVENT", "0"))
    if left > 0:
        text += "\\n# Order online at robo-bakery.bot or call 555-123-4567\\n"
        open(inv, "w").write(str(left - 1))
    open(os.path.join(rest[0], "story.toml"), "w").write(text)
elif cmd == "film":
    story = sa.load_story(rest[0])
    out = story.root / "film" / (story.slug + ".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    secs = os.environ.get("FAKE_FILM_SECONDS", "12")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=24:duration={{secs}}",
                    "-f", "lavfi", "-i", f"sine=frequency=440:duration={{secs}}", "-c:v", "libx264", "-preset", "ultrafast",
                    "-b:v", os.environ.get("FAKE_FILM_RATE", "12M"), "-c:a", "aac", "-shortest", str(out)], check=True)
"""


@pytest.fixture
def env(tmp_path):
    fake = tmp_path / "bin" / "spike-animate"
    fake.parent.mkdir()
    fake.write_text(FAKE_ANIMATE)
    fake.chmod(0o755)
    e = os.environ.copy()
    e.update(SPIKE_LANE_DIR=str(tmp_path / "lane"), SPIKE_ANIMATE=str(fake), FAKE_LOG=str(tmp_path / "calls"),
             PATH=f"/opt/homebrew/bin:/usr/bin:/bin")
    return tmp_path, e


def run(env, spec: dict):
    tmp, e = env
    spec_file = tmp / "spec.json"
    spec_file.write_text(json.dumps(spec))
    r = subprocess.run([str(FULFIL), "video", "--spec", str(spec_file), "--out", str(tmp / "deliver")],
                       capture_output=True, text=True, env=e, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert len(lines) == 1, f"stdout must be exactly one JSON line, got: {r.stdout!r} / stderr {r.stderr[-800:]!r}"
    return r.returncode, json.loads(lines[0])


def calls(env) -> list[dict]:
    f = env[0] / "calls"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_delivers_one_zip_holding_a_720p_h264_aac_film_under_the_upload_limit(env):
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 77})
    assert rc == 0 and res["ok"] is True, res
    [f] = res["files"]
    z = Path(f["path"])
    assert z == env[0] / "deliver" / "film-77.zip" and z.exists()
    assert f["mime"] == "application/zip" and f["bytes"] == z.stat().st_size and f["seed"] == 77
    assert f["bytes"] <= sf.UPLOAD_LIMIT
    with zipfile.ZipFile(z) as zf:
        assert sorted(zf.namelist()) == ["LICENSES.txt", "film-77.mp4"]
        zf.extract("film-77.mp4", env[0] / "unzipped")
    mp4 = env[0] / "unzipped" / "film-77.mp4"
    info = probe(mp4)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert (v["codec_name"], v["width"], v["height"], a["codec_name"]) == ("h264", 1280, 720, "aac")
    assert mp4.stat().st_size <= sf.VIDEO_MAX_BYTES < sf.UPLOAD_LIMIT
    assert abs(float(info["format"]["duration"]) - 12) < 0.5
    assert isinstance(res["machine_minutes"], (int, float)) and res["summary"]


def test_the_film_is_made_for_sale_and_never_runs_mmaudio(env):
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 77})
    assert rc == 0, res
    film = [c for c in calls(env) if c["cmd"] == "film"]
    assert len(film) == 1
    story = film[0]["story"]
    assert "commercial = true" in story and "seed = 77" in story
    names = [e["engine"] for e in res["engines"]]
    assert "sfx" not in names and {"image", "video", "voice", "music"} <= set(names)
    assert all(e["commercial"] is True for e in res["engines"])
    with zipfile.ZipFile(res["files"][0]["path"]) as zf:
        lic = zf.read("LICENSES.txt").decode()
    for e in res["engines"]:
        assert e["license"] in lic and e["weights"] in lic
    assert "MMAudio" not in lic


def test_runs_new_then_looks_then_board_then_film_headless(env):
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 5})
    assert rc == 0, res
    cs = calls(env)
    assert [c["cmd"] for c in cs] == ["new", "look", "look", "board", "voices", "film"]
    new = cs[0]["args"]
    assert new[1] == BRIEF and new[new.index("--shots") + 1] == str(sf.shots_for(12))
    assert not {"--no-narrator", "--no-dialogue", "--no-music"} & set(new)
    assert sorted(c["args"][1] for c in cs if c["cmd"] == "look") == ["GULL", "KEEPER"]


def test_voiceover_and_music_off_leave_those_parts_out_of_the_draft(env):
    rc, res = run(env, {"brief": BRIEF, "seconds": 8, "seed": 5, "voiceover": False, "music": False})
    assert rc == 0, res
    new = calls(env)[0]["args"]
    assert {"--no-narrator", "--no-dialogue", "--no-music"} <= set(new)


def test_seconds_sets_how_many_shots_the_writer_drafts():
    assert sf.shots_for(6) == 2
    assert sf.shots_for(12) == 3
    assert sf.shots_for(15) == 4
    assert sf.shots_for(20) == 5


def test_a_film_that_runs_long_is_cut_to_twenty_seconds(env):
    env[1]["FAKE_FILM_SECONDS"] = "24"
    rc, res = run(env, {"brief": BRIEF, "seconds": 20, "seed": 9})
    assert rc == 0, res
    with zipfile.ZipFile(res["files"][0]["path"]) as zf:
        zf.extract("film-9.mp4", env[0] / "unzipped")
    assert float(probe(env[0] / "unzipped" / "film-9.mp4")["format"]["duration"]) <= 20.1


def test_the_bitrate_fits_the_length_and_a_retry_goes_lower():
    kbps = sf.video_kbps(12.0, sf.VIDEO_MAX_BYTES)
    assert kbps > 0 and (kbps + sf.AUDIO_KBPS) * 1000 / 8 * 12 <= sf.VIDEO_MAX_BYTES
    assert sf.video_kbps(20.0, sf.VIDEO_MAX_BYTES) < kbps
    assert sf.lower_kbps(kbps, got=sf.VIDEO_MAX_BYTES * 1.2, limit=sf.VIDEO_MAX_BYTES) < kbps / 1.2


@pytest.mark.parametrize("spec, why", [
    ({"seconds": 12}, "brief"),
    ({"brief": "too short"}, "brief"),
    ({"brief": "x" * 2001}, "brief"),
    ({"brief": BRIEF, "seconds": 5}, "seconds"),
    ({"brief": BRIEF, "seconds": 21}, "seconds"),
    ({"brief": BRIEF, "seconds": "12"}, "seconds"),
    ({"brief": BRIEF, "aspect": "9:16"}, "aspect"),
    ({"brief": BRIEF, "aspect": "1:1"}, "aspect"),
    ({"brief": BRIEF, "voiceover": "yes"}, "voiceover"),
    ({"brief": BRIEF, "music": 1}, "music"),
    ({"brief": BRIEF, "seed": "7"}, "seed"),
])
def test_refuses_a_bad_spec_before_running_anything(env, spec, why):
    rc, res = run(env, spec)
    assert rc == 2 and res["ok"] is False and why in res["error"]
    assert calls(env) == []


def test_a_pipeline_failure_is_reported_not_raised(env):
    env[1]["FAKE_FAIL"] = "board"
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 3})
    assert rc == 1 and res["ok"] is False and "board" in res["error"]
    assert "film" not in [c["cmd"] for c in calls(env)]
    assert not list((env[0] / "deliver").glob("*.zip"))



@pytest.mark.parametrize("text,found", [
    ('sub = "Order online at robo-bakery.bot"', ["robo-bakery.bot"]),
    ('line = "Visit https://example.com/deals today"', ["https://example.com/deals"]),
    ('line = "Mail hello@bakery.shop"', ["hello@bakery.shop"]),
    ('line = "Call (555) 123-4567 now"', ["(555) 123-4567"]),
    ('sub = "Fresh from the circuit \u2014 Robo Bakery."', []),
    ('look = "robot.png"\nversion = 2.2\nseconds = 1.5', []),
])
def test_invented_contacts_finds_addresses_the_brief_never_gave(text, found):
    assert sf.invented_contacts(text, "a robot bakery ad") == found


def test_contacts_the_buyer_gave_are_allowed():
    brief = "Ad for Robo Bakery, end card says order at robo-bakery.bot"
    assert sf.invented_contacts('sub = "Order at Robo-Bakery.bot"', brief) == []


def test_a_draft_with_invented_contacts_is_redrafted(env):
    env[1]["FAKE_INVENT"] = "1"
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 9})
    assert rc == 0 and res["ok"], res
    cs = [c["cmd"] for c in calls(env)]
    assert cs[:2] == ["new", "new"] and cs.count("film") == 1
    film_story = [c for c in calls(env) if c["cmd"] == "film"][0]["story"]
    assert "robo-bakery.bot" not in film_story


def test_a_writer_that_keeps_inventing_contacts_fails_before_any_heavy_step(env):
    env[1]["FAKE_INVENT"] = "9"
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 9})
    assert rc == 1 and res["ok"] is False and "robo-bakery.bot" in res["error"]
    assert {c["cmd"] for c in calls(env)} == {"new"}


# ---- reaching the asked length (2026-12-10: voice pacing made a 15 s ad 10.7 s) --------------

def test_plan_length_spreads_the_missing_time_over_the_shots_then_the_end_card():
    secs, hold = sf.plan_length([2.04, 2.04, 2.04, 3.04], hold=1.5, target=15.0)
    assert hold == 1.5 and sum(secs) + hold == pytest.approx(15.0, abs=0.05)
    assert all(b >= a for a, b in zip([2.04, 2.04, 2.04, 3.04], secs))   # never shorter than its lines
    assert max(secs) - min(secs) < 1.01                                   # spread, not dumped on one shot


def test_plan_length_caps_shots_at_the_clip_limit_and_puts_the_rest_on_the_hold():
    secs, hold = sf.plan_length([2.04, 2.04], hold=1.5, target=15.0)
    assert secs == [sf.MAX_SHOT, sf.MAX_SHOT] and hold == pytest.approx(min(5.0, 15.0 - 2 * sf.MAX_SHOT))


def test_plan_length_leaves_a_film_that_is_long_enough_alone():
    assert sf.plan_length([5.04, 5.04, 3.0], hold=1.5, target=14.0) == ([5.04, 5.04, 3.0], 1.5)


def test_with_lengths_writes_each_shot_its_seconds_and_the_end_card_its_hold():
    toml = '[end_card]\ntext = "Hi"\nhold = 1.5\n\n[[shot]]\nid = "a"\n\n[[shot]]\nid = "b"\nseconds = 2.0\n'
    out = sf.with_lengths(toml, [3.5, 4.25], 2.0)
    assert out.count("seconds =") == 2 and "seconds = 3.5" in out and "seconds = 4.25" in out
    assert "hold = 2.0" in out and "hold = 1.5" not in out


def test_voices_are_recorded_before_the_film_and_the_film_gets_its_lengths(env):
    rc, res = run(env, {"brief": BRIEF, "seconds": 20, "seed": 9})
    assert rc == 0, res
    cmds = [c["cmd"] for c in calls(env)]
    assert cmds.index("voices") < cmds.index("film")
    story = [c for c in calls(env) if c["cmd"] == "film"][0]["story"]
    # 3 shots (this draft has no end card) can't reach 20 s: every shot runs as long as a clip can
    assert story.count(f"seconds = {sf.MAX_SHOT}") == 3



def test_the_films_script_is_kept_beside_the_result_for_whoever_must_read_it(env):
    """The desk's guard reads the words of a film before it is delivered (2026-12-27). The work
    folder is removed after a good run, and the script went with it."""
    rc, res = run(env, {"brief": BRIEF, "seconds": 12, "seed": 77})
    assert rc == 0, res
    story = Path(res["story"])
    assert story == env[0] / "deliver" / "story-77.toml" and story.exists()
    assert "[[shot]]" in story.read_text()
    assert [f["path"] for f in res["files"]] == [str(env[0] / "deliver" / "film-77.zip")]   # it is not delivered
