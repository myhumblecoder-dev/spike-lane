"""Measure spike-fulfil part on fixed briefs, against answers worked out by hand.

    python bench/part_bench.py [--runs 2] [--out DIR] [--look] [--held-out] [brief ...]

"ok" is the pipeline's own word. "correct" is the oracle's: the size, the through holes and (where
it can be worked out) the volume that the brief means, written down here before any run. A part
can be ok and wrong; that gap is what this measures. Stops if swap grows by more than 1 GB.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import fulfil_part as fp  # noqa: E402

# size: (low, high) per axis, or None where the brief leaves it open. volume in cm3.
BRIEFS = {
    "plate": {"brief": "A mounting plate, 40 x 20 x 5 mm, with two 5 mm holes through it, 8 mm from each short end.",
              "size": [(39.7, 40.3), (19.7, 20.3), (4.7, 5.3)], "holes": 2, "volume": (3.70, 3.90)},
    "spacer": {"brief": "A round spacer: outer diameter 12 mm, a 6.4 mm hole through the middle, 10 mm tall.",
               "size": [(11.7, 12.3), (11.7, 12.3), (9.7, 10.3)], "holes": 1, "volume": (0.77, 0.85)},
    "tray": {"brief": "A small open-top tray for desk clips: 80 mm wide, 40 mm deep and 25 mm tall outside, with walls and floor 3 mm thick.",
             "size": [(79.7, 80.3), (39.7, 40.3), (24.7, 25.3)], "holes": 0, "volume": (23.5, 25.8)},
    "bracket": {"brief": "An L-shaped shelf bracket. Each leg is 60 mm long, 25 mm wide and 4 mm thick. Two 4.5 mm screw holes in each leg. A triangular gusset between the legs for strength.",
                "size": [(59.7, 60.3), (24.7, 25.3), (59.7, 60.3)], "holes": 4, "volume": (11.0, 19.0)},
    "keytag": {"brief": "A keychain tag, 50 x 20 x 3 mm with rounded corners, a 4 mm hole at one end, and the word SPIKE raised 1 mm on top.",
               "size": [(49.7, 50.3), (19.7, 20.3), (3.7, 4.3)], "holes": 1, "volume": (2.7, 3.3)},
    "knob": {"brief": "A round knob, 35 mm diameter, 15 mm tall, with 12 grip flutes around the edge and a 6 mm D-shaft hole (flat at 4.5 mm) 10 mm deep from the bottom.",
             "size": [(34.7, 35.3), (34.7, 35.3), (14.7, 15.3)], "holes": 0, "volume": (11.0, 14.5)},
    "cableclip": {"brief": "A desk cable clip: a 30 x 20 mm flat base 3 mm thick, with a C-shaped ring on top that holds an 8 mm cable and has a 5 mm opening to push the cable in.",
                  "size": [(29.7, 30.3), (19.7, 20.3), (12.0, 19.0)], "holes": 0, "volume": (2.2, 4.4)},
    "phonestand": {"brief": "A phone stand, 80 mm wide. The phone leans back at 65 degrees and rests on a 12 mm lip. Stable base about 90 mm deep.",
                   "size": [(79.7, 80.3), (80.0, 100.0), None], "holes": 0, "volume": None},
}


# Briefs that the library and the prompts were never tuned on (written 2026-12-28, after round 3).
# A change that helps BRIEFS and hurts these is a change that learned the test.
HELD_OUT = {
    "washer": {"brief": "A flat washer: 20 mm outer diameter, an 8.4 mm hole, 2 mm thick.",
               "size": [(19.7, 20.3), (19.7, 20.3), (1.7, 2.3)], "holes": 1, "volume": (0.49, 0.55)},
    "block": {"brief": "A rectangular block, 30 x 15 x 10 mm, with one 5 mm hole straight through its 10 mm thickness, in the centre of the 30 x 15 face.",
              "size": [(29.7, 30.3), (14.7, 15.3), (9.7, 10.3)], "holes": 1, "volume": (4.2, 4.4)},
    "bin": {"brief": "A small parts bin, open at the top: 60 x 60 mm and 40 mm tall on the outside, with 2 mm walls and a 2 mm floor.",
            "size": [(59.7, 60.3), (59.7, 60.3), (39.7, 40.3)], "holes": 0, "volume": (24.0, 25.7)},
    "nameplate": {"brief": "A door name plate, 100 x 30 x 3 mm with rounded corners, two 3.5 mm screw holes 6 mm from each short end, and the word OFFICE raised 1.5 mm in the middle.",
                  "size": [(99.7, 100.3), (29.7, 30.3), (4.2, 4.8)], "holes": 2, "volume": (8.6, 9.9)},
    "sleeve": {"brief": "A hose adapter sleeve: a plain tube with a 25 mm outer diameter and a 19 mm inner diameter, 30 mm long.",
               "size": [(24.7, 25.3), (24.7, 25.3), (29.7, 30.3)], "holes": 1, "volume": (6.0, 6.45)},
    "standoff": {"brief": "A standoff: a round base 20 mm in diameter and 3 mm thick, with a round post 10 mm in diameter on top of it, 15 mm tall in total, and a 3.2 mm hole through the whole part along its axis.",
                 "size": [(19.7, 20.3), (19.7, 20.3), (14.7, 15.3)], "holes": 1, "volume": (1.68, 1.85)},
    "brace": {"brief": "A flat corner brace in an L shape: two arms, each 50 mm long and 15 mm wide, 3 mm thick, with one 4 mm hole near the end of each arm.",
              "size": [(49.7, 50.3), (49.7, 50.3), (2.7, 3.3)], "holes": 2, "volume": (3.55, 3.95)},
    "doorstop": {"brief": "A door stop wedge: 100 mm long and 40 mm wide, rising in a straight slope from nothing at one end to 25 mm at the other.",
                 "size": [(99.7, 100.3), (39.7, 40.3), (24.7, 25.3)], "holes": 0, "volume": (48.0, 52.0)},
}


def swap_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else 0.0


def correct(oracle: dict, measures: dict) -> list[str]:
    """What the oracle finds wrong with a part that the pipeline called ok."""
    wrong = []
    from itertools import permutations
    got = [measures[f"{axis} mm"] for axis in "xyz"]
    # A part may lie any way round: each span must hold one of the three measures, each used once.
    if not any(all(span is None or span[0] <= m <= span[1] for span, m in zip(oracle["size"], order)) for order in permutations(got)):
        wrong.append(f"size {got} fits {oracle['size']} in no orientation")
    if measures["through holes"] != oracle["holes"]:
        wrong.append(f"holes {measures['through holes']} not {oracle['holes']}")
    if oracle["volume"] and not oracle["volume"][0] <= measures["volume cm3"] <= oracle["volume"][1]:
        wrong.append(f"volume {measures['volume cm3']:g} not in {oracle['volume'][0]:g}-{oracle['volume'][1]:g}")
    if measures["pieces"] != 1:
        wrong.append(f"{measures['pieces']} pieces")
    return wrong


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("briefs", nargs="*")
    ap.add_argument("--held-out", action="store_true", help="run the briefs that nothing was tuned on")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--look", action="store_true", help="also let the model look at pictures of the part (off: it turned away right parts)")
    a = ap.parse_args(argv)
    out = a.out or Path(tempfile.mkdtemp(prefix="part-bench-"))
    briefs = HELD_OUT if a.held_out else BRIEFS
    a.briefs = a.briefs or list(briefs)
    start_swap = swap_mb()
    rows = []
    for name in a.briefs:
        for run in range(1, a.runs + 1):
            if swap_mb() - start_swap > 1024:
                print("stopped: swap grew by more than 1 GB", flush=True)
                return 3
            where = out / f"{name}-{run}"
            shutil.rmtree(where, ignore_errors=True)
            t0 = time.monotonic()
            look = fp.ollama_look if a.look else None
            res = fp.fulfil_part({"brief": briefs[name]["brief"]}, where, generate=fp.fc.ollama_generate, look=look)
            secs = round(time.monotonic() - t0, 1)
            wrong = correct(briefs[name], res["measures"]) if res["ok"] else None
            row = {"brief": name, "run": run, "ok": res["ok"], "correct": res["ok"] and not wrong, "tries": res.get("tries"),
                   "seconds": secs, "wrong": wrong, "error": (res.get("error") or "")[:300], "measures": res.get("measures")}
            rows.append(row)
            print(json.dumps(row), flush=True)
    fp.fc.unload_model()
    ok, right = sum(r["ok"] for r in rows), sum(r["correct"] for r in rows)
    secs = sorted(r["seconds"] for r in rows)
    print(json.dumps({"runs": len(rows), "ok": ok, "correct": right, "ok_but_wrong": ok - right,
                      "median_seconds": secs[len(secs) // 2], "swap_growth_mb": round(swap_mb() - start_swap), "out": str(out)}), flush=True)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
