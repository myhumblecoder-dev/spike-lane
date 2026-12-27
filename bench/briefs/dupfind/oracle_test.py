"""Hand-written checks of the buyer's criteria. The model never sees this file."""
import os
import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "dupfind.py", *args], capture_output=True, text=True, timeout=30)


def tree(tmp_path, files):
    for rel, data in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return str(tmp_path)


def _rel(line, root):
    """A printed path, relative to the folder: the tool may print it absolute or relative to the folder."""
    line = line.strip()
    if os.path.isabs(line):
        return os.path.relpath(line, root)
    if os.path.exists(os.path.join(root, line)):
        return os.path.normpath(line)
    return os.path.relpath(os.path.abspath(line), root)


def groups(stdout, root):
    """Groups of paths in the order printed."""
    out = []
    for block in stdout.strip().split("\n\n"):
        lines = [l for l in block.splitlines() if l.strip()]
        if lines:
            out.append([_rel(l, root) for l in lines])
    return out


def rel_groups(r, root):
    return [sorted(g) for g in groups(r.stdout, root)]


def test_finds_identical_files_recursively(tmp_path):
    root = tree(tmp_path, {"a.txt": b"same", "sub/b.txt": b"same", "c.txt": b"other"})
    r = run(root)
    assert r.returncode == 0 and rel_groups(r, root) == [["a.txt", os.path.join("sub", "b.txt")]]


def test_unique_files_are_not_printed(tmp_path):
    root = tree(tmp_path, {"a.txt": b"same", "b.txt": b"same", "lonely.txt": b"unique"})
    assert "lonely" not in run(root).stdout


def test_largest_group_first(tmp_path):
    root = tree(tmp_path, {"a1": b"AA", "a2": b"AA", "z1": b"ZZ", "z2": b"ZZ", "z3": b"ZZ"})
    assert rel_groups(run(root), root) == [["z1", "z2", "z3"], ["a1", "a2"]]


def test_equal_groups_by_alphabetically_first_path(tmp_path):
    root = tree(tmp_path, {"m1": b"MM", "m2": b"MM", "b1": b"BB", "b2": b"BB"})
    assert rel_groups(run(root), root) == [["b1", "b2"], ["m1", "m2"]]


def test_blank_line_between_groups_and_one_path_per_line(tmp_path):
    root = tree(tmp_path, {"a1": b"AA", "a2": b"AA", "b1": b"BB", "b2": b"BB"})
    out = run(root).stdout.strip()
    assert out.count("\n\n") == 1 and len([l for l in out.splitlines() if l.strip()]) == 4


def test_min_size_skips_small_files(tmp_path):
    root = tree(tmp_path, {"s1": b"xy", "s2": b"xy", "big1": b"x" * 100, "big2": b"x" * 100})
    assert rel_groups(run(root, "--min-size", "10"), root) == [["big1", "big2"]]


def test_same_size_different_content_is_no_group(tmp_path):
    root = tree(tmp_path, {"a": b"abcd", "b": b"abce"})
    r = run(root)
    assert r.returncode == 0 and r.stdout.strip() == ""


def test_missing_folder_exits_1_on_stderr(tmp_path):
    r = run(str(tmp_path / "nope"))
    assert r.returncode == 1 and r.stderr.strip()


def test_a_file_is_not_a_folder(tmp_path):
    f = tmp_path / "f.txt"
    f.write_text("x")
    r = run(str(f))
    assert r.returncode == 1 and r.stderr.strip()


def test_own_suite_passes_with_unittest():
    r = subprocess.run([sys.executable, "-m", "unittest"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-300:]
