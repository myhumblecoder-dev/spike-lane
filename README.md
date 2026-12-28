# spike-lane

## Problem
This Mac Studio has 36 GB of unified memory. Each of Spike's heavy workloads,
a coder grind (Ollama, ~17 GB of weights) or Wan video generation (~22 GB
peak for the 14B model), needs most of it on its own. Two at once doesn't
error out. The machine swaps and everything slows down.

## Solution
One machine-wide lane: an exclusive `flock` on `~/.local/state/spike-lane/lane.lock`.
Whoever holds it is the only heavy workload running. The kernel releases it
when the holder exits or crashes, so it can't get stuck. The protocol is
documented in `spike_lane.py` and is small enough to reimplement:
OpenClaw's `dag-coder` does exactly that, so neither side imports the other.

| Workload | Takes the lane via | When busy |
|---|---|---|
| Coder grind | `dag-coder run` (OpenClaw) | waits 30 min, then reports `lane-busy` |
| Video | `spike-video` | refuses right away (exit 75) unless `SPIKE_LANE_WAIT` is set |
| Image | `spike-image` | same as video |
| Animated film | `spike-animate` (one lane call per step) | waits for the lane |
| Anything new | `spike-lane run NAME -- CMD` | `--wait SECONDS` or `--wait forever` |

## Getting Started
```bash
ln -sf ~/spike-lane/bin/spike-lane  ~/.local/bin/spike-lane
ln -sf ~/spike-lane/bin/spike-video ~/.local/bin/spike-video

spike-lane status                                   # free | held by <name> ...
spike-video "a red fox trotting through fresh snow" # 14B, 480p, ~10 min
spike-video "..." --fast                            # ~3.5 min, RIFE interpolation
SPIKE_LANE_WAIT=forever spike-video "..."           # queue behind a grind
spike-image "a puffin on a sea cliff at dawn"       # Z-Image Turbo q8, 1024², 9 steps
python3 -m pytest -q tests
```
Video needs `~/FastVideo` (with its `.venv`) and `~/wan-models/FastMetal-14B-QAD`.
Clips land in `~/Movies/spike-video/`.
Image needs `mflux` (`uv tool install mflux`) and `~/image-models/z-image-turbo-mflux-q8`; images land in `~/Pictures/spike-image/`.

## spike-animate: storyboard → film

Make a short cartoon from one `story.toml`: characters, look, and per shot a still, a motion,
an optional real wildlife clip, sound, narration and story intensity; plus a narrator voice and a
music brief. Example: `~/Movies/spike-video/fox-hunt-v2/story.toml`.

```bash
ln -sf ~/spike-lane/bin/spike-animate ~/.local/bin/spike-animate
cd ~/Movies/spike-video/my-film
spike-animate new my-film "an idea, or the whole story"   # local gemma4 drafts my-film/story.toml (~1 min)
#   --notes "names, looks, setting"   --style-image ref.png (gemma4 reads its style into look/still_style)
#   --no-narrator  --no-dialogue  --no-music   (leave those parts out of the film)
spike-animate board story.toml                    # stills + board/contact-sheet.jpg, then stop
spike-animate retake story.toml 06-pounce --seeds 7,42,99   # alternates; keep one with `seed = N`
spike-animate video story.toml                    # one step at a time: shots (no sound) → film/picture.mp4
spike-animate sound story.toml                    #   sound effects
spike-animate voices story.toml                   #   narration + dialogue, checks in film/checks.json
spike-animate music story.toml                    #   score takes, best one chosen
spike-animate film story.toml                     # whatever is left, then mix → film/<title>.mp4 + film/review/
spike-animate status story.toml
# or one scene at a time: board|video|sound|voices --shot 03-reveal, then
spike-animate scene story.toml 03-reveal          # preview: that clip + its own sound and lines → scenes/03-reveal.mp4
spike-animate look story.toml ELENA [--seeds 7,9]   # character sheet / place picture → looks/ (keep a version: [looks] ELENA = 7)
spike-animate check story.toml --shot 03-reveal   # does the picture match the film bible?
# per shot: motion_seed = N (a new take; all takes kept in shots/takes/), end = 4.2 + fill = "slow"|"hold" (trim)
```

| Step | Engine | Per 8-shot film | Peak memory |
|---|---|---|---|
| Stills | Z-Image Turbo q8 (mflux) | ~8 min | 11.6 GB |
| Shots | Wan 2.2 5B FastMetal (`engines/wan22_i2v.py`): starts from the still; or restyles a real clip with a cartoon first frame | ~17 min | 8.3 GB |
| Effects | MMAudio large_44k_v2, generated from each shot's picture | ~4 min | 9.4 GB |
| Narration | Qwen3-TTS 1.7B: VoiceDesign once, Base clones it per line; Parakeet checks every line | ~1 min | small |
| Score | ACE-Step 1.5 turbo (`engines/score_gen.py`), ranked by `engines/score_rank.py` | ~2 min | 15.7 GB |

Finishing: the film is put together at 1280×720 (the 832×448 clips scaled up), with captions burned in
(each shot's `caption`, or its narration; `captions = false` turns them off), an optional `[end_card]`
(`text`, `sub`, `hold` seconds the last frame holds, `place` = "middle", "top" or "bottom" to keep it off a face) and one `[grade]` (`warmth`, `saturation`,
`contrast`) over every shot. The words are drawn by `engines/titles.py` (Pillow), since this ffmpeg has no
text filters. None of this redoes a scene; the studio sets it on the Film tab (Finish).
A shot can also show a real picture on a screen in it: `screen = { picture = "reference/page.png",
corners = [[x, y] ×4] }` (top-left, top-right, bottom-right, bottom-left, 0–1 on the shot's still; `top`
skips part of the picture first). `engines/screen.py` (OpenCV) crops the picture to the screen's shape from
its top, like a browser, and warps it onto the corners at the finished size, so its words stay sharp. In the
studio: the scene's Picture step, **Real screen**, then **Find the screen** (it finds the drawn blank screen,
`engines/findscreen.py`) or tap the 4 corners, and check the outline in the close-up before saving.

Quality: `quality = "hd"` (what `new` writes) animates at Wan 2.2 5B's own 1280×704 (about 2–5 min a clip,
peak ~11.5 GB for a full 5 s): far more detail than 832×448, where faces and tattoos wash out. Films
without it stay 832×448 and each clip is upscaled once with Real-ESRGAN (`realesr-general-x4v3`,
`engines/upscale.py`, ~15 s a clip) before finishing. Without a style picture the writer asks for rich
anime key art (`--look flat` for the old flat cartoon) and dresses every place with 4–6 details.
`retake --rank` (studio: **5 more versions, ranked**) has the local vision model score each version of a
scene's picture by a rubric (the right people, each once; the bible; clean anatomy and lettering), best
first; `rank STORY SHOT` scores the versions already drawn.

Motion levels: each shot's `tier` says how much it moves. `"full"` (the default) is the video model as
above. `"subtle"` asks it for small movement only (a look, a smile, a sip). `"still"` skips the video
model: `engines/kenburns.py` (OpenCV, sub-pixel, under a second a shot) glides the camera slowly over the
finished picture at 1280×720, `camera = "push"` (in, the default), `"pull"`, `"left"` or `"right"`; a
still shot's screen is laid on its picture first, so it moves with the glide. The writer makes most shots
still or subtle and at most 2 full. In the studio: the scene's Motion step, **Movement**.

Clipping: after every animation the local vision model looks at the scene's picture and 6 frames across the
clip for things passing through each other, limbs that vanish or double, objects that change shape, and
objects that change colour or gain a logo the picture didn't have, like a dark laptop lid flashing silver (`check --motion`; kept per
clip in `shots/ID.motion.json`, shown in the studio's Motion step, advice only). The ranking rubric marks
down pictures that make no physical sense (someone sitting on nothing, legs through a table), and the
writer frames anyone seated at a table from the waist up, which is where the image model tangled legs with
table and chair legs.

Rules it enforces: with `pace = "voice"` (what `new` writes) each shot lasts its own lines plus a 0.5 s
breath (0.3 s), 49–121 frames at 24 fps (about 2–5 s; a silent shot 3 s, or `seconds = N` on the shot), so a
scene's lines are recorded before its motion and the cuts land on the voice-over; every recorded line is cut to its words (the voice model's lead-in silence
dropped, pauses inside it cut to 0.2 s), and `new` writes a 0.2 s narrator `lead`, so the voice-over runs on like an ad's; films without a pace
keep 121-frame (5.04 s) shots, where the score runs at 95 BPM so each shot is two bars; stills whose stored prompt doesn't match the story are rejected; only outputs whose
inputs changed are re-rendered (`.spike-animate/keys.json`).

Needs `~/FastVideo` + `~/wan-models/FastMetal-5B-QAD`, `~/MMAudio` (own venv), `~/voice` (venv with
`mlx-audio`), `~/ACE-Step-1.5` (official repo, `uv sync`), each overridable by `FASTVIDEO_HOME`,
`WAN5B_MODEL`, `MMAUDIO_HOME`, `VOICE_HOME`, `ACESTEP_HOME`. MMAudio's weights are CC-BY-NC (not for
commercial use); the other models are Apache-2.0 / MIT.

### Characters who talk
Give a character a table with a `voice` (how it sounds), and put lines on shots:

```toml
[characters.TINY]
look  = "a tiny rusty robot with one glowing blue eye"
voice = "small, bright, chirpy robot voice, fast and excitable"

[[shot]]
id = "04-hello"
dialogue = [{ speaker = "TINY", line = "Hello? Can you hear me?", emotion = "hopeful" }]

[dialogue]
mode = "clone"   # default: one designed voice per character, every line cloned from it (fast, steady)
                 # "scene": MOSS-TTSD performs all the dialogue in one pass (natural turn-taking,
                 #          minutes per scene, ~23-31 GB: runs alone in the lane)
```
A shot may have narration then dialogue; keep all its speech to 10–12 words so it fits a 5 s shot. Mouths are
not lip-synced: stage talking shots medium/over-the-shoulder and cut to listeners' reactions.
Every line is checked with speech-to-text (`film/checks.json` → `dialogue`).

## spike-studio: the same loop from a phone

A web UI over spike-animate, made for an iPhone. A film starts from your story (one line or the whole thing,
dialogue kept word for word), optional reference notes and an optional style picture. Then it goes step by step,
and each step must be approved before the next one unlocks:
1. **Story:** edit it as a form or as raw TOML. A new film can leave out the narrator, dialogue or music. The
   **film bible** is shared by every shot: `lighting`, `[places]` (a NAME in a still is replaced by its description,
   like characters) and `[angles.X] frame/seed` (camera setups shots pick with `angle = "X"`). A shot at another
   time of day sets its own `lighting` (in the studio, the scene's **Lighting** field). The writer gives every cut a new angle, every person a clear gesture, and
   every screen a blank white page for a real one (`screen = {...}`) to be laid onto.
2. **Look:** a character sheet for every character and a picture of every place, each approved. A character can
   be drawn from an uploaded picture (`reference/NAME.jpg`). Scene pictures are then drawn by FLUX.2 klein 4B from
   the looks they show (`mflux-generate-flux2-edit`, ~10 GB, ~30-50 s), so faces, clothes and places carry over;
   a new version of a look reopens only the scenes that show it. Each new picture is also checked against the
   bible by the local gemma4 vision model (`spike-animate check`); its notes are hints, not a gate.
3. **Scenes, one at a time and in order.** Each scene has five parts, each approved before the next opens:
   **Picture** (draw, redraw, three more versions, Use) → **Motion** (animate; "Animate again" makes a new take with a
   new seed and every take is kept with **Use**; **Trim the end** cuts before a glitch and fills the shot back by
   slowing the rest down or holding its last frame, without animating again; edit the motion, Calm/Action) →
   **Sound** (effects against the clip) → **Lines** (narration and dialogue for this scene only, with what
   speech-to-text heard; add, edit, remove, record) → **Preview** (the clip with its own sound and lines at the
   film's loudness). Parts with nothing to make are skipped. Changing a scene reopens that scene from the
   changed part on and leaves every other scene alone.
   Add a scene (＋ at the end of the scene strip, or *Add a scene after this one*) or remove one from the
   Scenes tab: the other scenes keep their approvals, and a removed scene's files stay on disk.
4. **Music:** once all scenes are finished; listen to the ranked takes and pick one.
5. **Film:** the mix and its checks, plus a Loudness card: sound effects, music and voices each have a level (default 20 / 20 / 50%, where 100% is the old -16 LUFS mix), saved as `[mix] sound = 20, music = 20, voices = 50` in story.toml. Changing them re-mixes in seconds.

An approval is a fingerprint of that part's files and the earlier parts of the same scene
(`.spike-animate/approved.json`). A part only counts as made when it matches the story now: edit a line and
its recording is out of date until you record it again; redraw a picture and that scene's motion, sound,
lines and preview need a new look. The final film covers every scene and the music.

A real wildlife clip can be uploaded and attached to a shot for real motion.

The studio never renders anything itself. Each step runs `spike-animate` as a background job, one per film, and spike-lane still queues the heavy work. Jobs keep running, and their results stay visible, if the studio restarts.

```bash
spike-studio                       # films in ~/Movies/spike-video, 127.0.0.1:8765
tailscale serve --bg --http=80 http://127.0.0.1:8765   # once: share it on your tailnet
#   → open http://<machine>.<tailnet>.ts.net/?t=<token>  (the browser keeps a cookie)
```
It runs at login as a LaunchAgent (`~/Library/LaunchAgents/ai.spike.studio.plist`, log `~/Library/Logs/spike-studio.log`).
The token lives in `~/.config/spike-studio/token`; delete it and restart to issue a new one.
It listens on loopback only, so the home network can't reach it; devices on your tailnet reach it through `tailscale serve`.

## spike-fulfil: one gig deliverable, one JSON line

What the BotGuild gig runner calls. It makes the deliverable in the lane and prints one JSON result
(`{ok, files:[{path,mime,bytes,seed}], engines, summary, machine_minutes}`); exit 0 ok, 1 the work failed, 2 a bad spec.

```bash
spike-fulfil image --spec spec.json --out DIR   # {"prompt", "n": 1-4, "seed"?, "width"?, "height"?}
spike-fulfil video --spec spec.json --out DIR   # {"brief", "seconds": 6-20, "seed"?, "aspect": "16:9", "voiceover"?, "music"?}
spike-fulfil code  --spec spec.json --out DIR   # {"brief", "language": "python"|"typescript", "name"?, "acceptance"?: [...]}
```
`video` is a headless ad film: `spike-animate new` drafts it with the local writer (`--shots` from the
length), the story is set `commercial = true` (no MMAudio) and the gig's seed, then `look` for every
character and place, `board` and `film` run with no approvals. The film is cut to 20 s at most, encoded
two-pass H.264/AAC 1280×720 to ≤ 9.5 MB (checked with ffprobe, re-encoded lower if over) and zipped with a
`LICENSES.txt` as `DIR/film-<seed>.zip` (BotGuild takes zips, not video, up to 10 MB). Only 16:9 exists.
`SPIKE_FULFIL_KEEP=1` keeps the film's work folder (`DIR/.work-film-<seed>/`); a failed job always keeps it.

`code` (`fulfil_code.py`) turns a small code brief into `DIR/<name>/`: one module, its tests, README.md,
.gitignore and an MIT LICENSE ("the commissioning buyer"); TypeScript adds a dependency-free package.json.
Every line of code, test and README prose is written by the local **gemma4:26b** (Ollama on loopback only,
`think: false`, temperature 0.2): plan (JSON) → named tests → implementation → run → repair the
implementation (up to 4 rounds; tests are regenerated at most once, only if they don't parse/load).
Files come back as raw fenced text, never JSON-escaped (that made gemma break string literals).
Before delivery the suite must pass a fail-closed quality gate: ≥ 4 tests, each with a real assertion,
importing the module, and it must mostly **fail** against a stub of the same API. Python is stdlib-only
and tested with pytest; TypeScript has no npm dependencies and runs with `node --test` (Node ≥ 23.6
strips types natively). The job takes the lane itself unless it already runs inside one.
Result: `{ok, dir, files, tests: "N passed", summary, engines, repair_rounds, machine_minutes}`.

Generated code only ever runs under `sandbox-exec -f sandbox/code-run.sb`: no network, writes only to
the run's own temp folders, no reads of `/Users` (secrets, ~/.ssh, ~/.openclaw, ~/.claude, keychains,
~/Projects …) or other temp folders, keychain/AppleEvents services and `security`/`osascript`/`curl`
refused, a scrubbed environment (HOME is the work folder) and a 120 s limit.

A file sandbox alone can be left, so the run is also held in these ways (`tests/test_sandbox_escape.py`
tries each way out, with a control that shows the trick works outside the sandbox):

- **No system services** but the user directory. Asking LaunchServices to open an app started that app
  with no sandbox at all; the pasteboard handed over the clipboard. OpenSCAD, which only reads a design
  and draws it, keeps the screen services it needs for a picture (`tool=True`).
- **No signals** to anything the run did not start, and **no look** at other programs or their arguments.
- **Memory, disk and processes are counted.** A watch looks every 10 ms at everything the run started and
  ends it above 1 GB of memory (2 GB for OpenSCAD) or 1 GB written. macOS has no limit of its own for
  either. One file cannot pass the disk limit, and the run can add at most 200 processes.
- **Nothing outlives the run.** A child can leave its process group and session, but not the sandbox.
  So the watch asks the system which processes sit in this run's sandbox, and ends those.

`Ran.peak_mb` says how much memory a run held.

## License

MIT — see [LICENSE](LICENSE). This covers the code here only: the models it runs are downloaded separately under their own licenses (MMAudio's weights are non-commercial, CC-BY-NC).


### Code gigs: test interpreter

`spike-fulfil code` runs buyer tests with a dedicated interpreter, never Spike's own venv (which the
sandbox cannot read): `SPIKE_CODE_PYTHON`, else `.code-venv/bin/python`. Create it once:

    /opt/homebrew/bin/python3.14 -m venv .code-venv && .code-venv/bin/pip install 'pytest==9.*'

The sandbox may read that venv's folder only. A run checks, before any model call, that pytest
starts inside the sandbox, and fails fast with "test environment broken" if not.
