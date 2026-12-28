"""spike-fulfil part: a buyer's brief becomes a print-ready 3D part with measured proof.

The local model writes the design in OpenSCAD. The harness never trusts a draft: it builds it with
the real OpenSCAD in the sandbox, measures the solid that came out, and sends what it measured back
until the part is what the brief asked for. Only the model is scripted here (it is I/O)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fulfil_code as fc  # noqa: E402
import fulfil_part as fp  # noqa: E402

FULFIL = ROOT / "bin" / "spike-fulfil"
BRIEF = "A mounting plate, 40 x 20 x 5 mm, with two 5 mm holes through it, 8 mm from each short end."
PLATE = """plate = [40, 20, 5];   // the plate, mm
hole_d = 5;             // screw holes
difference() {
  cube(plate);
  translate([8, 10, -1]) cylinder(d = hole_d, h = 7);
  translate([32, 10, -1]) cylinder(d = hole_d, h = 7);
}
"""
PLAN = {"name": "mounting-plate", "summary": "A flat plate with two screw holes.",
        "size_mm": [40, 20, 5], "through_holes": 2,
        "steps": ["plate 40 x 20 x 5", "less two holes, diameter 5, depth 5"], "volume_mm3": "40*20*5 - 2*pi*2.5*2.5*5"}


class Scripted:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, prompt, schema):
        self.prompts.append(prompt)
        assert self.replies, f"asked the model more than scripted; last prompt: {prompt[:300]}"
        return self.replies.pop(0)


def scad(text):
    return {"content": text}


@pytest.fixture(autouse=True)
def private_lane(tmp_path, monkeypatch):
    monkeypatch.setenv("SPIKE_LANE_DIR", str(tmp_path / "lane"))
    monkeypatch.delenv("SPIKE_LANE_HOLDER", raising=False)


def build(tmp_path, src, name="t", fn="$fn = 48;\n"):
    """The real OpenSCAD makes an STL from `src`."""
    f = tmp_path / f"{name}.scad"
    f.write_text(fn + src)
    stl = tmp_path / f"{name}.stl"
    r = subprocess.run(["openscad", "--backend=manifold", "--hardwarnings", "--export-format", "binstl", "-o", str(stl), str(f)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return stl


# --- the spec --------------------------------------------------------------------------------------

def test_spec_needs_a_brief_and_takes_a_size_with_open_axes():
    job = fp.check_spec({"brief": BRIEF, "name": "My Plate!", "size_mm": [40, None, 5]})
    assert job.name == "my-plate" and job.size_mm == (40.0, None, 5.0)
    assert fp.check_spec({"brief": BRIEF}).size_mm is None
    for bad in [{}, {"brief": "too short"}, {"brief": BRIEF, "size_mm": [40, 20]}, {"brief": BRIEF, "size_mm": [40, 20, -1]},
                {"brief": BRIEF, "size_mm": [40, 20, 900]}, {"brief": BRIEF, "size_mm": "40x20x5"}]:
        with pytest.raises(fp.SpecError):
            fp.check_spec(bad)


# --- the design never reads a file --------------------------------------------------------------------

@pytest.mark.parametrize("line", ['import("/etc/passwd");', 'include <../secrets.scad>', 'use <MCAD/gears.scad>',
                                  'surface(file = "/Users/spike/x.png");', 'x = import ( "a.stl" );'])
def test_a_design_that_reads_a_file_is_refused_before_it_is_built(line):
    assert fp.scan_scad(PLATE + line) is not None


def test_a_plain_design_passes_and_a_comment_does_not_trip_the_scan():
    assert fp.scan_scad(PLATE + "// use M4 screws; include a washer. /* import nothing */\n") is None
    assert fp.scan_scad("x" * 200_000) is not None      # no design of a small part is this long


# --- what the solid is, read from the file ------------------------------------------------------------

def test_facts_of_a_plate_with_two_holes(tmp_path):
    f = fp.stl_facts(build(tmp_path, PLATE))
    assert [round(v, 3) for v in f["size_mm"]] == [40, 20, 5]
    assert [round(v, 3) for v in f["min_mm"]] == [0, 0, 0]
    assert f["watertight"] is True and f["bodies"] == 1 and f["through_holes"] == 2
    assert f["volume_cm3"] == pytest.approx((40 * 20 * 5 - 2 * 3.14159 * 2.5 ** 2 * 5) / 1000, rel=0.01)
    assert f["triangles"] > 50


def test_facts_count_separate_bodies_and_see_a_solid_that_is_not_closed(tmp_path):
    two = fp.stl_facts(build(tmp_path, "cube(10); translate([30, 0, 0]) cube(10);", "two"))
    assert two["bodies"] == 2 and two["through_holes"] == 0
    stl = build(tmp_path, "cube(10);", "open")
    raw = stl.read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    stl.write_bytes(raw[:80] + struct.pack("<I", n - 1) + raw[84:84 + 50 * (n - 1)])     # one triangle torn out
    assert fp.stl_facts(stl)["watertight"] is False


def test_facts_measure_what_hangs_in_the_air(tmp_path):
    # A table: the underside of the top hangs free. A plain block has nothing that hangs.
    table = fp.stl_facts(build(tmp_path, "translate([0,0,20]) cube([40,40,3]); cube([5,5,20]); translate([35,35,0]) cube([5,5,20]);", "table"))
    assert table["overhang_cm2"] == pytest.approx((40 * 40 - 2 * 25) / 100, rel=0.02)
    assert fp.stl_facts(build(tmp_path, "cube(10);", "block"))["overhang_cm2"] == 0


def test_a_file_that_is_no_stl_gives_no_facts(tmp_path):
    (tmp_path / "x.stl").write_bytes(b"solid nothing")
    with pytest.raises(ValueError):
        fp.stl_facts(tmp_path / "x.stl")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_corner_that_is_no_number_is_refused(tmp_path, bad):
    """A size or a volume worked out from such a corner is nonsense, and a comparison with it is always false."""
    import struct
    raw = bytearray(build(tmp_path, PLATE).read_bytes())
    struct.pack_into("<f", raw, 84 + 12 + 4, bad)          # y of the first corner of the first triangle
    (tmp_path / "bad.stl").write_bytes(raw)
    with pytest.raises(ValueError, match="number"):
        fp.stl_facts(tmp_path / "bad.stl")


# --- what is wrong with it, in words the model can act on --------------------------------------------

GOOD = {"size_mm": (40.0, 20.0, 5.0), "min_mm": (0.0, 0.0, 0.0), "watertight": True, "bodies": 1, "through_holes": 2,
        "volume_cm3": 3.8, "triangles": 200, "overhang_cm2": 0.0}


def test_a_part_that_matches_has_no_problems():
    assert fp.part_problems(GOOD, {"size_mm": (40, 20, 5), "through_holes": 2}) == []
    assert fp.part_problems(GOOD, {"size_mm": (40, None, 5), "through_holes": None}) == []
    # within a third of a millimetre, or one and a half percent
    assert fp.part_problems({**GOOD, "size_mm": (40.25, 20.0, 5.0)}, {"size_mm": (40, 20, 5), "through_holes": 2}) == []


def test_each_problem_names_what_was_measured_and_what_was_asked():
    want = {"size_mm": (40, 20, 5), "through_holes": 2}
    [size] = fp.part_problems({**GOOD, "size_mm": (53.85, 20.0, 5.0)}, want)
    assert "53.85" in size and "40" in size
    [holes] = fp.part_problems({**GOOD, "through_holes": 0}, want)
    assert "0" in holes and "2" in holes and "hole" in holes
    [pieces] = fp.part_problems({**GOOD, "bodies": 3}, want)
    assert "3 separate pieces" in pieces
    [floats] = fp.part_problems({**GOOD, "min_mm": (0.0, 0.0, 2.5)}, want)
    assert "z = 2.5" in floats
    [closed] = fp.part_problems({**GOOD, "watertight": False}, want)
    assert "closed" in closed
    [bed] = fp.part_problems({**GOOD, "size_mm": (300.0, 20.0, 5.0)}, {"size_mm": None, "through_holes": None})
    assert "220" in bed


# --- the library of proven shapes: each is measured, not trusted ---------------------------------------

def lib(tmp_path, body, name):
    return fp.stl_facts(build(tmp_path, body + "\n" + fp.LIBRARY, name))


def test_library_plate_tube_and_holes_measure_as_written(tmp_path):
    plate = lib(tmp_path, "difference() { rounded_plate([50, 20, 3], 4); hole(4, 3, [8, 10]); slot(4, 14, 3, [30, 10]); "
                          "countersunk_hole(3, 6, 3, [44, 10]); }", "plate")
    assert [round(v, 2) for v in plate["size_mm"]] == [50, 20, 3] and plate["through_holes"] == 3 and plate["bodies"] == 1
    tube = lib(tmp_path, "tube(20, 16, 10);", "tube")
    assert [round(v, 2) for v in tube["size_mm"]] == [20, 20, 10] and tube["through_holes"] == 1
    assert tube["volume_cm3"] == pytest.approx(3.14159 * (10 ** 2 - 8 ** 2) * 10 / 1000, rel=0.01)


def test_library_clip_holds_its_rod_and_opens_upward(tmp_path):
    clip = lib(tmp_path, "c_clip(8, 2.5, 20, 5);", "clip")
    # id + 2 walls across, the width, and the ring's height less what the 5 mm opening cuts from its top:
    # 6.5 + sqrt(6.5^2 - 2.5^2) = 12.5
    assert [round(v, 2) for v in clip["size_mm"]] == [13, 20, 12.5]
    assert clip["min_mm"][2] == pytest.approx(0, abs=0.01) and clip["through_holes"] == 0 and clip["bodies"] == 1
    # the opening is narrower than the rod, and at the top: a 4 mm bar laid across the top closes the C into a ring
    closed = lib(tmp_path, "union() { c_clip(8, 2.5, 20, 5); translate([-3, 0, 11]) cube([6, 20, 2]); }", "closed")
    assert closed["through_holes"] == 1


def test_library_knob_keeps_its_diameter_and_its_shaft_hole_is_blind(tmp_path):
    knob = lib(tmp_path, "difference() { fluted_knob(35, 15); d_shaft_hole(6, 4.5, 10); }", "knob")
    assert [round(v, 2) for v in knob["size_mm"]] == [35, 35, 15] and knob["through_holes"] == 0 and knob["bodies"] == 1
    solid = lib(tmp_path, "fluted_knob(35, 15);", "solid")
    assert solid["volume_cm3"] - knob["volume_cm3"] == pytest.approx(0.25, abs=0.06)     # a 6 mm D-shaft, 10 mm deep


def test_library_gusset_wedge_and_text_join_their_part(tmp_path):
    bracket = lib(tmp_path, "union() { cube([4, 25, 60]); cube([60, 25, 4]); translate([4, 10, 4]) gusset(30, 5); }", "bracket")
    assert bracket["bodies"] == 1 and [round(v, 2) for v in bracket["size_mm"]] == [60, 25, 60]
    wedge = lib(tmp_path, "wedge(20, 30, 10);", "wedge")
    assert [round(v, 2) for v in wedge["size_mm"]] == [20, 30, 10] and wedge["volume_cm3"] == pytest.approx(3.0, rel=0.01)
    tag = lib(tmp_path, 'union() { rounded_plate([50, 20, 3], 4); raised_text("SPIKE", 30, 1.2, [25, 10, 2.8]); }', "tag")
    assert tag["bodies"] == 1 and [round(v, 2) for v in tag["size_mm"]] == [50, 20, 4]
    # a place given as [x, y] stands on z = 0, and does not break the build (bench, 2026-12-28)
    flat = lib(tmp_path, 'raised_text("OK", 20, 2, [0, 0]);', "flat")
    assert flat["min_mm"][2] == 0 and round(flat["size_mm"][2], 2) == 2


def test_every_library_shape_is_named_in_what_the_model_is_told():
    import re
    names = re.findall(r"^module (\w+)", fp.LIBRARY, re.M)
    assert len(names) >= 11
    for name in names:
        assert name + "(" in fp.LIBRARY_DOC, name


# --- the job: plan, design, build, measure, repair -----------------------------------------------------

def run(tmp_path, *replies, look=None, spec=None, tries=4):
    model = Scripted(*replies)
    res = fp.fulfil_part(spec or {"brief": BRIEF}, tmp_path / "out", generate=model, look=look, tries=tries)
    return res, model


def test_a_good_design_becomes_print_ready_files_with_what_was_measured(tmp_path):
    res, model = run(tmp_path, PLAN, scad(PLATE))
    assert res["ok"], res
    names = sorted(Path(f["path"]).name for f in res["files"])
    assert names == ["README.md", "mounting-plate.3mf", "mounting-plate.scad", "mounting-plate.stl",
                     "preview-front.png", "preview-iso.png", "preview-top.png"]
    assert all(Path(f["path"]).stat().st_size == f["bytes"] > 0 and f["mime"] for f in res["files"])
    assert res["measures"] == {"x mm": 40.0, "y mm": 20.0, "z mm": 5.0, "volume cm3": pytest.approx(3.8, abs=0.05),
                               "through holes": 2, "pieces": 1, "overhang cm2": 0.0, "triangles": res["measures"]["triangles"]}
    by = {c["name"]: c for c in res["checks"]}
    assert by["the design builds without a warning"]["passed"] and by["the solid is closed and in one piece"]["passed"]
    assert by["the size is what the brief asks for"]["detail"] == {"asked": [40, 20, 5], "measured": [40.0, 20.0, 5.0]}
    assert by["the through holes are what the brief asks for"]["detail"] == {"asked": 2, "measured": 2}
    assert res["tries"] == 1 and {e["engine"] for e in res["engines"]} == {"coder", "cad"}
    # The delivered design stands alone: it builds again from the one file, to the same solid.
    again = fp.stl_facts(build(tmp_path, (tmp_path / "out" / "mounting-plate.scad").read_text(), "again", fn=""))
    assert again["size_mm"] == (40.0, 20.0, 5.0) and again["through_holes"] == 2
    readme = (tmp_path / "out" / "README.md").read_text()
    assert "40 × 20 × 5 mm" in readme and "does not print" in readme and "MIT" in readme
    assert BRIEF in model.prompts[0] and "rounded_plate(" in model.prompts[1]
    # the model continues a text: the prompt must end by asking for one fenced block
    assert model.prompts[1].rstrip().endswith("```openscad block and nothing else.")


def test_what_was_measured_goes_back_to_the_model_until_the_part_is_right(tmp_path):
    too_long = PLATE.replace("[40, 20, 5]", "[53.85, 20, 5]")
    res, model = run(tmp_path, PLAN, scad(too_long), scad(PLATE))
    assert res["ok"] and res["tries"] == 2
    repair = model.prompts[2]
    assert "53.85 x 20 x 5" in repair and "40 x 20 x 5" in repair and "plate = [53.85, 20, 5]" in repair


def test_a_design_that_does_not_build_goes_back_with_openscads_own_words(tmp_path):
    broken = PLATE.replace("cube(plate);", "cube(plate) x = radians(3);")
    res, model = run(tmp_path, PLAN, scad(broken), scad(PLATE))
    assert res["ok"] and res["tries"] == 2
    assert "line 4" in model.prompts[2]
    unknown = PLATE + "y = radians(3);\n"                    # OpenSCAD only warns here; a warning is a no
    res, model = run(tmp_path / "b", PLAN, scad(unknown), scad(PLATE))
    assert res["ok"] and "radians" in model.prompts[2]


def test_a_design_that_reads_a_file_is_never_built_and_fails_the_job_if_it_stays(tmp_path):
    evil = PLATE + 'import("/etc/passwd");\n'
    res, model = run(tmp_path, PLAN, scad(evil), scad(evil), tries=2)
    assert res["ok"] is False and "reads a file" in res["error"]
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").glob("*.stl"))


def test_the_spec_s_own_size_beats_the_models_plan(tmp_path):
    res, model = run(tmp_path, {**PLAN, "size_mm": [41, 20, 5]}, scad(PLATE), spec={"brief": BRIEF, "size_mm": [40, None, 5], "name": "plate"})
    assert res["ok"] and {Path(f["path"]).stem for f in res["files"]} >= {"plate"}


def test_a_look_that_finds_a_fault_sends_the_design_back(tmp_path):
    seen = []

    def look(prompt, images, schema):
        seen.append((prompt, images))
        return {"matches": len(seen) > 1, "problems": [] if len(seen) > 1 else ["the holes are missing"]}
    res, model = run(tmp_path, PLAN, scad(PLATE), scad(PLATE), look=look)
    assert res["ok"] and res["tries"] == 2
    assert BRIEF in seen[0][0] and len(seen[0][1]) == 3 and all(img[:4] == b"\x89PNG" for img in seen[0][1])
    assert "the holes are missing" in model.prompts[2]
    assert {c["name"]: c["passed"] for c in res["checks"]}["the model looked at pictures of the part and found it right"] is True


def test_a_part_that_never_comes_right_fails_with_the_last_problems(tmp_path):
    bad = PLATE.replace("[40, 20, 5]", "[53.85, 20, 5]")
    res, _ = run(tmp_path, PLAN, scad(bad), scad(bad), scad(bad), tries=3)
    assert res == {"ok": False, "error": res["error"]} and "53.85" in res["error"] and "3 tries" in res["error"]


def test_cli_makes_a_part_spec_error_exit_2(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"brief": "short"}))
    env = {**os.environ, "SPIKE_LANE_DIR": str(tmp_path / "lane")}
    env.pop("SPIKE_LANE_HOLDER", None)
    r = subprocess.run([sys.executable, str(FULFIL), "part", "--spec", str(spec), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 2 and json.loads(r.stdout.strip().splitlines()[-1])["ok"] is False


# --- a part may lie any way round: 60 x 25 x 60 standing is 60 x 60 x 25 on its side (bench, 2026-12-28) --

def test_sizes_match_in_any_orientation():
    lying = {**GOOD, "size_mm": (60.0, 60.0, 25.0)}
    assert fp.part_problems(lying, {"size_mm": (60, 25, 60), "through_holes": 2}) == []
    assert fp.part_problems({**GOOD, "size_mm": (5.0, 40.0, 20.0)}, {"size_mm": (40, 20, 5), "through_holes": 2}) == []
    # an open axis takes whatever is left over
    assert fp.part_problems({**GOOD, "size_mm": (14.0, 30.0, 20.0)}, {"size_mm": (30, 20, None), "through_holes": 2}) == []
    assert fp.part_problems({**GOOD, "size_mm": (90.0, 80.0, 70.0)}, {"size_mm": (80, None, None), "through_holes": 2}) == []


def test_a_size_that_fits_no_orientation_is_named_with_all_three_measures():
    [size] = fp.part_problems({**GOOD, "size_mm": (60.0, 40.0, 25.0)}, {"size_mm": (60, 25, 60), "through_holes": 2})
    assert "60 x 40 x 25" in size and "60 x 25 x 60" in size and "any way round" in size
    [one] = fp.part_problems({**GOOD, "size_mm": (53.85, 20.0, 5.0)}, {"size_mm": (40, 20, 5), "through_holes": 2})
    assert "53.85" in one and "40" in one


def test_too_many_holes_and_too_few_get_different_advice():
    want = {"size_mm": (40, 20, 5), "through_holes": 0}
    [many] = fp.part_problems({**GOOD, "through_holes": 1}, want)
    assert "must stop inside" in many and "cut all the way" not in many
    [few] = fp.part_problems({**GOOD, "through_holes": 0}, {**want, "through_holes": 2})
    assert "cut all the way through" in few and "must stop inside" not in few


# --- the library refuses sizes that make no part, in words the model can act on (bench, 2026-12-28) -----

def refused(tmp_path, body, name):
    f = tmp_path / f"{name}.scad"
    f.write_text("$fn = 48;\n" + body + "\n" + fp.LIBRARY)
    r = subprocess.run(["openscad", "--backend=manifold", "--hardwarnings", "--export-format", "binstl", "-o", str(tmp_path / f"{name}.stl"), str(f)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0, "OpenSCAD built it"
    return r.stderr


def test_library_refuses_flutes_that_eat_the_knob_and_a_tube_with_no_wall(tmp_path):
    assert "flute_d" in refused(tmp_path, "fluted_knob(35, 15, 12, 25);", "knob")
    assert "id must be smaller than od" in refused(tmp_path, "tube(12, 12, 10);", "tube")
    assert "gap must be smaller than id" in refused(tmp_path, "c_clip(8, 2.5, 20, 9);", "clip")
    assert "wall" in refused(tmp_path, "open_box([80, 40, 25], 30, 3);", "box")


def test_library_open_box_is_open_at_the_top_with_the_walls_and_floor_asked_for(tmp_path):
    box = lib(tmp_path, "open_box([80, 40, 25], 3, 3);", "box")
    assert [round(v, 2) for v in box["size_mm"]] == [80, 40, 25] and box["through_holes"] == 0 and box["bodies"] == 1
    assert box["volume_cm3"] == pytest.approx((80 * 40 * 25 - 74 * 34 * 22) / 1000, rel=0.01)
    # open at the top: a lid laid on it closes a hollow, and the hollow is then a second surface
    assert box["overhang_cm2"] == 0


def test_the_engine_s_error_for_a_library_refusal_keeps_the_library_s_own_words(tmp_path):
    bad = "fluted_knob(35, 15, 12, 25);\n"
    good = "fluted_knob(35, 15, 12, 4);\n"
    res, model = run(tmp_path, {**PLAN, "name": "knob", "size_mm": [35, 35, 15], "through_holes": 0,
                                "volume_mm3": "pi*17.5*17.5*15 - 12*2*2*15"}, scad(bad), scad(good))
    assert res["ok"] and res["tries"] == 2 and "flute_d" in model.prompts[2]


# --- the volume, worked out a second way (held-out bench, 2026-12-28) ------------------------------------
# A washer that came out as a square plate had the right size and one hole. Its volume was wrong.
# So the plan carries the volume as a formula from the brief, the harness works it out, and the
# built part has to agree. Two answers from two routes: a wrong shape rarely matches both.

def test_a_volume_formula_is_worked_out_by_the_harness_and_nothing_else_is_run():
    assert fp.safe_volume("40*20*5 - 2*pi*2.5*2.5*5") == pytest.approx(3.804, abs=0.01)
    assert fp.safe_volume("pi*(25/2)*(25/2)*30 − π*9.5^2*30") == pytest.approx(6.22, abs=0.01)
    for bad in ["__import__('os').system('id')", "40*20*5; 1", "open('x')", "a*b", "", "9**9**9**9", "1/0", "-5"]:
        with pytest.raises(fp.SpecError):
            fp.safe_volume(bad)


def test_a_part_with_the_right_size_and_holes_but_the_wrong_volume_goes_back(tmp_path):
    fat_holes = PLATE.replace("hole_d = 5;", "hole_d = 12;")        # same size, same two holes, far less material
    res, model = run(tmp_path, PLAN, scad(fat_holes), scad(PLATE))
    assert res["ok"] and res["tries"] == 2
    repair = model.prompts[2]
    assert "2.87" in repair and "3.8" in repair and "plate 40 x 20 x 5" in repair
    by = {c["name"]: c for c in res["checks"]}
    assert by["the volume is what the brief works out to"]["detail"] == {"worked out cm3": 3.804, "measured cm3": pytest.approx(3.8, abs=0.05)}


def test_the_plan_s_steps_reach_the_design_prompt_and_a_plan_without_a_usable_formula_is_asked_again(tmp_path):
    res, model = run(tmp_path, {**PLAN, "volume_mm3": "about 4 cubic centimetres"}, PLAN, scad(PLATE))
    assert res["ok"] and len(model.prompts) == 3
    assert "less two holes, diameter 5, depth 5" in model.prompts[2]


def test_volume_within_a_tenth_is_no_problem():
    assert fp.part_problems({**GOOD, "volume_cm3": 3.5}, {"size_mm": (40, 20, 5), "through_holes": 2, "volume_cm3": 3.8}) == []
    [vol] = fp.part_problems({**GOOD, "volume_cm3": 3.2}, {"size_mm": (40, 20, 5), "through_holes": 2, "volume_cm3": 3.8, "steps": ["plate"]})
    assert "3.2" in vol and "3.8" in vol


def test_a_second_try_after_a_part_with_letters_does_not_trip_over_what_openscad_left_behind(tmp_path):
    """OpenSCAD keeps a font cache in a folder of its own beside the design (bench, 2026-12-28: the
    key tag died with a PermissionError on its second try)."""
    tag = 'union() { rounded_plate([50, 20, 3], 4); raised_text("SPIKE", 30, 1, [25, 10, 2.8]); }\n'
    plan = {**PLAN, "name": "tag", "size_mm": [50, 20, 3.8], "through_holes": 0, "volume_mm3": "50*20*3"}
    res, _ = run(tmp_path, plan, scad(tag.replace("[50, 20, 3]", "[70, 20, 3]")), scad(tag))
    assert res["ok"], res
    assert res["tries"] == 2 and all(Path(f["path"]).is_file() for f in res["files"])
