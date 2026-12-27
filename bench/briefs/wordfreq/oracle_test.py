"""Hand-written checks of the buyer's criteria. The model never sees this file."""
import subprocess
import sys


def run(*args):
    return subprocess.run([sys.executable, "wordfreq.py", *args], capture_output=True, text=True, timeout=30)


def write(tmp_path, text, name="t.txt"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_counts_most_frequent_first(tmp_path):
    r = run(write(tmp_path, "b a b a b c\n"))
    assert r.returncode == 0 and r.stdout.splitlines() == ["b 3", "a 2", "c 1"]


def test_ties_are_alphabetical(tmp_path):
    r = run(write(tmp_path, "pear apple pear apple zebra mango\n"))
    assert r.stdout.splitlines() == ["apple 2", "pear 2", "mango 1", "zebra 1"]


def test_case_insensitive_and_lowercased(tmp_path):
    r = run(write(tmp_path, "The the THE cat\n"))
    assert r.stdout.splitlines() == ["the 3", "cat 1"]


def test_apostrophes_and_digits_are_word_characters(tmp_path):
    r = run(write(tmp_path, "don't don't stop; route66 route66 route66!\n"))
    assert r.stdout.splitlines() == ["route66 3", "don't 2", "stop 1"]


def test_other_characters_separate_words(tmp_path):
    r = run(write(tmp_path, "dog-eared,book.dog\n"))
    assert r.stdout.splitlines() == ["dog 2", "book 1", "eared 1"]


def test_default_is_top_10(tmp_path):
    text = " ".join(f"w{i:02d} " * (20 - i) for i in range(15))
    r = run(write(tmp_path, text))
    assert len(r.stdout.splitlines()) == 10 and r.stdout.splitlines()[0] == "w00 20"


def test_top_n(tmp_path):
    r = run(write(tmp_path, "a a a b b c\n"), "--top", "2")
    assert r.stdout.splitlines() == ["a 3", "b 2"]


def test_missing_file_exits_1_on_stderr(tmp_path):
    r = run(str(tmp_path / "nope.txt"))
    assert r.returncode == 1 and r.stderr.strip() and not r.stdout.strip()


def test_empty_file_prints_nothing(tmp_path):
    r = run(write(tmp_path, ""))
    assert r.returncode == 0 and r.stdout == ""


def test_own_suite_passes_with_unittest():
    r = subprocess.run([sys.executable, "-m", "unittest"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-300:]
