"""spike-fulfil — make one gig's deliverable in the lane and print exactly one JSON result.

    spike-fulfil image --spec SPEC.json --out DIR
    spike-fulfil video --spec SPEC.json --out DIR
    spike-fulfil code  --spec SPEC.json --out DIR
    spike-fulfil part  --spec SPEC.json --out DIR

Spec (image): {"prompt": str, "n": 1-4, "seed"?: int, "width"?: 256-2048, "height"?: 256-2048}
Spec (video): {"brief": str (20-2000 chars), "seconds"?: 6-20 (15), "seed"?: int, "aspect"?: "16:9",
               "voiceover"?: bool (true), "music"?: bool (true)}
      A commercial ad film drafted by the local writer and made headless by spike-animate (no MMAudio),
      encoded to fit BotGuild's upload limit and zipped with its LICENSES.txt: DIR/film-<seed>.zip.
Spec (code):  {"brief": str, "language": "python"|"typescript", "name"?: slug, "acceptance"?: [str]}
      Source + passing tests written only by the local gemma4:26b (fulfil_code.py), in DIR/<name>/;
      its result is {"ok", "dir", "files", "tests", "summary", "engines", "machine_minutes"}.
Spec (part):  {"brief": str (20-2000 chars), "name"?: slug, "size_mm"?: [x, y, z] (a number or null each)}
      A print-ready 3D part designed in OpenSCAD by the local gemma4:26b and measured after it is built
      (fulfil_part.py): DIR/<name>.scad, .stl, .3mf, three pictures and a README.
Result: {"ok", "files": [{"path", "mime", "bytes", "seed"}], "summary", "engines", "machine_minutes"}
        or {"ok": false, "error"}.  Exit 0 ok, 1 the work failed, 2 a bad spec.

The gig runner (~/.openclaw/scripts/gig-runner) is the caller; everything it needs is on stdout,
everything human-readable goes to stderr. Epic 14.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from spike_animate import (ENGINE_LICENSES, licenses_used, load_story, media_seconds,  # noqa: E402
                           StoryError, shot_len, shot_seconds)
from fulfil_code import SpecError as CodeSpecError, fulfil_code  # noqa: E402
from fulfil_part import SpecError as PartSpecError, fulfil_part  # noqa: E402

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


# --- video: a short commercial ad film (D7: <= 20 s, <= 9.5 MB, zipped) ----------------------

VIDEO_MAX_BYTES = int(9.5 * 1024 * 1024)   # the mp4; the zip around it stays under UPLOAD_LIMIT
MAX_SECONDS = 20
AUDIO_KBPS = 128
MAX_VIDEO_KBPS = 8000                      # a short film needs no more; it doesn't have to fill the limit
ASPECTS = ("16:9",)                        # the pipeline finishes at 1280x720 only
END_HOLD = 1.5                             # the end card's held last frame (spike-animate's default)
SHOT_SECONDS = 3.5                         # a voice-paced shot: a short line, a breath


def shots_for(seconds: int) -> int:
    """How many shots the writer drafts for a film of about `seconds`."""
    return max(2, min(5, round((seconds - END_HOLD) / SHOT_SECONDS)))


def video_kbps(seconds: float, max_bytes: int) -> int:
    """The video bitrate that fits `seconds` of film (with its audio) in `max_bytes`, with a 3% margin for the container."""
    return int(min(MAX_VIDEO_KBPS, max_bytes * 8 * 0.97 / seconds / 1000 - AUDIO_KBPS))


def lower_kbps(kbps: int, got: float, limit: int) -> int:
    """The bitrate for another try after an encode came out `got` bytes against `limit`."""
    return int(kbps * limit / got * 0.9)


def _video_spec(spec: dict) -> dict:
    brief = spec.get("brief")
    if not isinstance(brief, str) or not 20 <= len(brief.strip()) <= 2000:
        raise SpecError("spec needs a brief of 20-2000 characters")
    seconds = spec.get("seconds", 15)
    if not isinstance(seconds, int) or isinstance(seconds, bool) or not 6 <= seconds <= MAX_SECONDS:
        raise SpecError(f"seconds must be an integer 6-{MAX_SECONDS}")
    seed = spec.get("seed", random.randrange(1, 2**31 - 1))
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise SpecError("seed must be an integer")
    aspect = spec.get("aspect", "16:9")
    if aspect not in ASPECTS:
        raise SpecError(f"aspect must be {' or '.join(ASPECTS)}: films are finished at 1280x720")
    out = {"brief": " ".join(brief.split()), "seconds": seconds, "seed": seed}   # one line: it heads story.toml as a comment
    for part in ("voiceover", "music"):
        v = spec.get(part, True)
        if not isinstance(v, bool):
            raise SpecError(f"{part} must be true or false")
        out[part] = v
    return out


_CONTACT = re.compile(
    r"https?://[^\s\"']+"
    r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|io|ai|app|bot|co|dev|shop|store|xyz|me|tv|us|uk|info|biz|site|online)\b"
    r"|\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b", re.I)
DRAFT_TRIES = 3


def invented_contacts(story_toml: str, brief: str) -> list[str]:
    """Web addresses, emails and phone numbers in the draft that the buyer's brief never gave.

    The local writer happily ends an ad on "Order online at robo-bakery.bot" (live, 2026-12-10).
    A client ad pointing at a made-up address is a defect, so these are found, not trusted."""
    given = brief.lower()
    out: list[str] = []
    for m in _CONTACT.finditer(story_toml):
        hit = m.group(0).rstrip(".,;:")
        if hit.lower() not in given and hit not in out:
            out.append(hit)
    return out


def for_sale(story_toml: str, seed: int) -> str:
    """The drafted story made commercial (only commercially licensed engines) with the gig's seed."""
    head, sep, tables = story_toml.partition("\n[")
    head = re.sub(r"(?m)^(seed|commercial)\s*=.*\n?", "", head).rstrip("\n")
    return f"{head}\ncommercial = true\nseed = {seed}\n{sep}{tables}"


MAX_SHOT = math.floor(shot_seconds() * 1000) / 1000   # the longest clip the video model makes
HOLD_MAX = 5.0                         # spike-animate's limit on an end card's hold
LENGTH_SLACK = 0.3


def plan_length(lens: list[float], hold: float, target: float) -> tuple[list[float], float]:
    """Shot lengths and end-card hold that bring a voice-paced film up to `target` seconds.

    Voice pacing cuts each shot a breath after its lines, so a terse script runs short (a 15 s ask
    came out 10.7 s, 2026-12-10). The missing time goes to the shots evenly — the animation plays
    longer, never shorter than its lines — up to the clip limit; what is left holds the end card,
    which the score covers. Nothing is padded with a frozen, silent frame."""
    secs = [min(MAX_SHOT, math.floor(x * 1000 + 1e-6) / 1000) for x in lens]
    missing = target - sum(secs) - hold
    if missing <= LENGTH_SLACK:
        return secs, hold
    while missing > 1e-6:
        open_ = [i for i, x in enumerate(secs) if x < MAX_SHOT - 1e-6]
        if not open_:
            break
        share = missing / len(open_)
        for i in open_:
            add = min(share, MAX_SHOT - secs[i])
            secs[i] = min(MAX_SHOT, math.floor((secs[i] + add) * 1000 + 1e-6) / 1000)
            missing -= add
    return secs, round(min(HOLD_MAX, hold + max(0.0, missing)), 3)


def with_lengths(story_toml: str, secs: list[float], hold: float | None) -> str:
    """story.toml with each [[shot]]'s `seconds` and the [end_card]'s `hold` set."""
    out, section, k = [], None, 0
    for line in story_toml.splitlines():
        head = line.strip()
        if head.startswith("["):
            section = head
            out.append(line)
            if head == "[[shot]]":
                out.append(f"seconds = {secs[k]}")
                k += 1
            elif head == "[end_card]" and hold is not None:
                out.append(f"hold = {hold}")
            continue
        if section == "[[shot]]" and re.match(r"seconds\s*=", head):
            continue
        if section == "[end_card]" and hold is not None and re.match(r"hold\s*=", head):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def encode_for_upload(src: Path, dst: Path, max_bytes: int, work: Path) -> int:
    """H.264/AAC 1280x720, two-pass at a bitrate the length allows; re-encoded lower while it's over. Its bytes."""
    seconds = min(media_seconds(src), MAX_SECONDS)
    kbps = video_kbps(seconds, max_bytes)
    common = ["-i", str(src), "-t", f"{seconds:.3f}", "-vf", "scale=1280:720,setsar=1", "-c:v", "libx264",
              "-preset", "medium", "-pix_fmt", "yuv420p", "-passlogfile", str(work / "x264")]
    for _ in range(3):
        for p, tail in ((1, ["-an", "-f", "mp4", os.devnull]),
                        (2, ["-map", "0:v:0", "-map", "0:a:0?", "-c:a", "aac", "-b:a", f"{AUDIO_KBPS}k", "-ac", "2",
                             "-movflags", "+faststart", str(dst)])):
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", *common, "-b:v", f"{kbps}k", "-pass", str(p), *tail],
                               capture_output=True, text=True, cwd=work)
            if r.returncode != 0:
                raise RuntimeError(f"ffmpeg encode failed: {r.stderr.strip()[-300:]}")
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=size", "-of", "csv=p=0", str(dst)],
                               capture_output=True, text=True)
        size = int(probe.stdout.strip() or 0)
        if 0 < size <= max_bytes:
            return size
        print(f"encode at {kbps} kbps came out {size} bytes; trying lower", file=sys.stderr)
        kbps = lower_kbps(kbps, size or max_bytes * 2, max_bytes)
    raise RuntimeError(f"could not encode the film under {max_bytes} bytes")


def _licenses_txt(engines: list[dict]) -> str:
    rows = [f"- {e['engine']}: {e['weights']} ({e['license']}, commercial use allowed)" for e in engines]
    return ("This film was made locally on one machine with these models, all licensed for commercial use.\n"
            "No model with a non-commercial license was used.\n\n" + "\n".join(rows) + "\n")


def fulfil_video(spec: dict, out: Path) -> dict:
    s = _video_spec(spec)
    out.mkdir(parents=True, exist_ok=True)
    animate = os.environ.get("SPIKE_ANIMATE") or str(HERE / "bin" / "spike-animate")
    env = {**os.environ, "SPIKE_LANE_WAIT": "forever"}   # every heavy step queues for the lane
    seed, t0 = s["seed"], time.monotonic()
    work = out / f".work-film-{seed}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    folder, story_file = work / "film", work / "film" / "story.toml"

    def step(name: str, *args) -> str | None:
        r = subprocess.run([animate, name, *map(str, args)], env=env, stdout=sys.stderr, stderr=sys.stderr)
        return None if r.returncode == 0 else f"spike-animate {name} failed (exit {r.returncode}); work kept in {work}"

    n = shots_for(s["seconds"])
    flags = ([] if s["voiceover"] else ["--no-narrator", "--no-dialogue"]) + ([] if s["music"] else ["--no-music"])
    notes = (f"This is a {s['seconds']}-second ad film for a client, made for sale: {n} short shots, "
             "upbeat and clear, ending on the product or the brand line. Never invent a web address, "
             "email, phone number, price or offer that the idea does not give.")
    for _ in range(DRAFT_TRIES):
        shutil.rmtree(folder, ignore_errors=True)
        err = step("new", folder, s["brief"], "--shots", n, "--notes", notes, *flags)
        if err:
            return {"ok": False, "error": err}
        invented = invented_contacts(story_file.read_text(), s["brief"])
        if not invented:
            break
        print(f"draft invented {invented}; redrafting", file=sys.stderr)
    else:
        return {"ok": False, "error": f"the writer kept inventing contact details not in the brief: "
                                      f"{', '.join(invented)}; work kept in {work}"}
    story_file.write_text(for_sale(story_file.read_text(), seed))
    story = load_story(story_file)
    for name in [*story.characters, *story.places]:
        err = step("look", story_file, name)
        if err:
            return {"ok": False, "error": err}
    err = step("board", story_file) or step("voices", story_file)
    if err:
        return {"ok": False, "error": err}
    try:
        story = load_story(story_file)            # lines recorded: each shot now knows its length
        secs, hold = plan_length([shot_len(story, sh) for sh in story.shots],
                                 story.end_card.hold if story.end_card else 0.0, float(s["seconds"]))
        story_file.write_text(with_lengths(story_file.read_text(), secs, hold if story.end_card else None))
        story = load_story(story_file)
    except StoryError as e:
        return {"ok": False, "error": f"could not set the film's length: {e}; work kept in {work}"}
    err = step("film", story_file)
    if err:
        return {"ok": False, "error": err}
    film = story.root / "film" / f"{story.slug}.mp4"
    if not film.exists():
        return {"ok": False, "error": f"spike-animate film made no {film.name}; work kept in {work}"}
    mp4 = work / f"film-{seed}.mp4"
    try:
        size = encode_for_upload(film, mp4, VIDEO_MAX_BYTES, work)
    except (RuntimeError, ValueError) as e:
        return {"ok": False, "error": str(e)}
    engines = licenses_used(load_story(story_file))
    final = out / f"film-{seed}.zip"
    with zipfile.ZipFile(final, "w", zipfile.ZIP_STORED) as zf:
        zf.write(mp4, mp4.name)
        zf.writestr("LICENSES.txt", _licenses_txt(engines))
    zbytes = final.stat().st_size
    if zbytes > UPLOAD_LIMIT:
        final.unlink()
        return {"ok": False, "error": f"{final.name} is {zbytes} bytes, over the 10 MB upload limit"}
    seconds = media_seconds(mp4)
    # The film's words stay beside the result: a guard has to read them before the film goes out.
    kept_story = out / f"story-{seed}.toml"
    shutil.copyfile(story_file, kept_story)
    if not os.environ.get("SPIKE_FULFIL_KEEP"):
        shutil.rmtree(work, ignore_errors=True)
    return {"ok": True, "files": [{"path": str(final), "mime": "application/zip", "bytes": zbytes, "seed": seed}],
            "story": str(kept_story), "engines": engines,
            "summary": f"{seconds:.1f} s 1280x720 H.264/AAC ad film \"{story.title}\" ({size} bytes), zipped with "
                       "LICENSES.txt; made locally with commercially licensed models only (no MMAudio).",
            "machine_minutes": round((time.monotonic() - t0) / 60, 2)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="spike-fulfil", description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["image", "video", "code", "part"])
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    try:
        spec = json.loads(a.spec.read_text())
        if not isinstance(spec, dict):
            raise SpecError("spec must be a JSON object")
        res = {"image": fulfil_image, "video": fulfil_video, "code": fulfil_code, "part": fulfil_part}[a.kind](spec, a.out)
        rc = 0 if res["ok"] else 1
    except (SpecError, CodeSpecError, PartSpecError, json.JSONDecodeError, OSError) as e:
        res, rc = {"ok": False, "error": str(e)}, 2
    print(json.dumps(res), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
