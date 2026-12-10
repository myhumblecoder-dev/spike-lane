"""Rank score takes by how well they follow the film: per-shot loudness against the story's
intensity arc, a hit at the story's peak, and a tempo that stays locked to the edit.
usage: score_rank.py SPEC.json OUT.json TAKE.wav [TAKE.wav ...]
SPEC: {"shot_len", "starts" (optional: each shot's start, for shots of different lengths), "total",
       "arc": [per-shot intensity], "hit": seconds, "bpm"}
Writes OUT.json: [{"take", "score", "arc_r", "hit", "tempo", "covers", "shot_db"}], best first.
A take whose music stops before the film ends ranks below every take that plays to the end
(`covers` = audible length / film length): ACE-Step often winds up seconds early on short pieces.
Needs librosa (MMAudio's venv has it)."""
import json
import sys
from pathlib import Path

import librosa
import numpy as np

spec = json.loads(Path(sys.argv[1]).read_text())
shot, arc, hit_at, bpm = spec["shot_len"], np.array(spec["arc"], float), spec["hit"], spec["bpm"]
starts = spec.get("starts") or [i * shot for i in range(len(arc))]
bounds = list(zip(starts, starts[1:] + [spec.get("total", starts[-1] + shot)]))

rows = []
for path in sys.argv[3:]:
    y, sr = librosa.load(path, sr=22050, mono=True)
    rms = librosa.feature.rms(y=y, hop_length=512)[0]
    t = librosa.times_like(rms, sr=sr, hop_length=512)
    db = np.array([20 * np.log10(np.sqrt(np.mean(rms[(t >= a) & (t < b)] ** 2)) + 1e-9) for a, b in bounds])
    arc_r = float(np.corrcoef(db, arc)[0, 1]) if arc.std() > 0 else 0.0
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    win = (t >= hit_at - 0.3) & (t <= hit_at + 0.5)
    hit = float(onset[win].max() / (np.median(onset) + 1e-9)) if win.any() else 0.0
    tempo = float(np.atleast_1d(librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=512,
                                                        start_bpm=bpm)[0])[0])
    locked = min(abs(tempo - m) for m in (bpm, bpm / 2, bpm * 2)) < 4
    level = 20 * np.log10(rms + 1e-9)
    loud = t[level > level.max() - 30]
    total = bounds[-1][1]
    covers = min(1.0, float(loud.max()) / total) if loud.size else 0.0
    score = arc_r + 0.05 * min(hit, 10) + (0.2 if locked else 0)
    if covers < 0.97:   # silent before the end: below any take that plays through (scores live in about -1..1.7)
        score -= 3 + 3 * (1 - covers)
    rows.append({"take": path, "score": round(score, 3), "arc_r": round(arc_r, 3), "hit": round(hit, 1),
                 "tempo": round(tempo, 1), "covers": round(covers, 3),
                 "shot_db": [round(float(d - db.max()), 1) for d in db]})

rows.sort(key=lambda r: r["score"], reverse=True)
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
for r in rows:
    print(f"{Path(r['take']).name:14} score {r['score']:5.2f}  arc r={r['arc_r']:+.2f}  hit {r['hit']:4.1f}x  "
          f"tempo {r['tempo']:5.1f}  covers {r['covers']:.0%}")
