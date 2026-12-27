"""Hand-written checks of the buyer's criteria. The model never sees this file."""
import json
import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "csv2json.py", *args], capture_output=True, text=True, timeout=30)


def write(tmp_path, text):
    p = tmp_path / "in.csv"
    p.write_text(text)
    return str(p)


def test_rows_become_objects_keyed_by_header(tmp_path):
    r = run(write(tmp_path, "name,age\nAda,36\nBob,41\n"))
    assert r.returncode == 0 and json.loads(r.stdout) == [{"name": "Ada", "age": "36"}, {"name": "Bob", "age": "41"}]


def test_values_stay_strings(tmp_path):
    assert json.loads(run(write(tmp_path, "n\n7\n")).stdout) == [{"n": "7"}]


def test_one_line_without_indent(tmp_path):
    assert len(run(write(tmp_path, "a,b\n1,2\n3,4\n")).stdout.strip().splitlines()) == 1


def test_indent_pretty_prints(tmp_path):
    r = run(write(tmp_path, "a\n1\n"), "--indent", "4")
    assert json.loads(r.stdout) == [{"a": "1"}] and '\n        "a": "1"' in r.stdout


def test_quoted_comma(tmp_path):
    assert json.loads(run(write(tmp_path, 'name,note\nAda,"hello, world"\n')).stdout) == [{"name": "Ada", "note": "hello, world"}]


def test_quoted_newline(tmp_path):
    assert json.loads(run(write(tmp_path, 'name,note\nAda,"two\nlines"\n')).stdout) == [{"name": "Ada", "note": "two\nlines"}]


def test_header_only_prints_empty_array(tmp_path):
    r = run(write(tmp_path, "a,b\n"))
    assert r.returncode == 0 and json.loads(r.stdout) == []


def test_empty_file_prints_empty_array(tmp_path):
    r = run(write(tmp_path, ""))
    assert r.returncode == 0 and json.loads(r.stdout) == []


def test_missing_file_exits_1_on_stderr(tmp_path):
    r = run(str(tmp_path / "nope.csv"))
    assert r.returncode == 1 and r.stderr.strip()


def test_non_ascii_survives(tmp_path):
    assert json.loads(run(write(tmp_path, "city\nZürich\n")).stdout) == [{"city": "Zürich"}]


def test_own_suite_passes_with_unittest():
    r = subprocess.run([sys.executable, "-m", "unittest"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-300:]
