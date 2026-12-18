"""spike-fulfil code: a buyer's small code brief becomes a folder of source + passing tests, written
only by the local model (gemma4:26b). Generated code runs only under sandbox-exec. Epic 14.

Only the model is scripted (it is I/O); sandbox-exec, pytest and node run for real."""
from __future__ import annotations

import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fulfil_code as fc  # noqa: E402

FULFIL = ROOT / "bin" / "spike-fulfil"

# --- fixtures: what a well-behaved model would write ----------------------------------------

PLAN = {
    "module": "wordfreq",
    "summary": "Count word frequencies in text and list the most common words.",
    "api": ["count_words(text: str) -> dict[str, int]", "top_words(text: str, n: int) -> list[tuple[str, int]]"],
    "tests": [
        {"name": "test_counts_are_case_insensitive", "criterion": "words are counted case-insensitively"},
        {"name": "test_punctuation_is_ignored", "criterion": "punctuation is not part of a word"},
        {"name": "test_top_words_orders_by_count_then_word", "criterion": "top words by count, ties by word"},
        {"name": "test_empty_text_has_no_words", "criterion": "empty text counts nothing"},
    ],
}

GOOD_IMPL = '''"""Word frequencies."""
import re


def count_words(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for w in re.findall(r"[a-z']+", text.lower()):
        counts[w] = counts.get(w, 0) + 1
    return counts


def top_words(text: str, n: int) -> list[tuple[str, int]]:
    return sorted(count_words(text).items(), key=lambda kv: (-kv[1], kv[0]))[:n]
'''

BUGGY_IMPL = GOOD_IMPL.replace("text.lower()", "text").replace("[a-z']+", "[A-Za-z']+")

GOOD_TESTS = '''from wordfreq import count_words, top_words


def test_counts_are_case_insensitive():
    assert count_words("The the THE") == {"the": 3}


def test_punctuation_is_ignored():
    assert count_words("hi, hi!") == {"hi": 2}


def test_top_words_orders_by_count_then_word():
    assert top_words("b a b c a b", 2) == [("b", 3), ("a", 2)]


def test_empty_text_has_no_words():
    assert count_words("") == {}
'''

# Non-trivial on paper, but every test passes against a stub that raises: worthless.
STUB_PASSING_TESTS = '''import pytest
import wordfreq


def test_a():
    with pytest.raises(Exception):
        wordfreq.count_words(None)


def test_b():
    with pytest.raises(Exception):
        wordfreq.top_words(None, 1)


def test_c():
    with pytest.raises(Exception):
        wordfreq.count_words(3)


def test_d():
    with pytest.raises(Exception):
        wordfreq.top_words(3, "x")
'''

README = "# wordfreq\n\nCounts words.\n\n## Usage\n\n```python\nfrom wordfreq import count_words\n```\n\n" \
         "## Tests\n\n```bash\npython3 -m pytest -q\n```\n"

TS_PLAN = {**PLAN, "api": ["countWords(text: string): Record<string, number>",
                           "topWords(text: string, n: number): [string, number][]"],
           "tests": [{"name": n, "criterion": c} for n, c in [
               ("counts are case-insensitive", "case-insensitive"), ("punctuation is ignored", "punctuation"),
               ("top words order by count then word", "ordering"), ("empty text has no words", "empty")]]}

TS_IMPL = '''export function countWords(text: string): Record<string, number> {
  const counts: Record<string, number> = {};
  for (const w of text.toLowerCase().match(/[a-z']+/g) ?? []) counts[w] = (counts[w] ?? 0) + 1;
  return counts;
}

export function topWords(text: string, n: number): [string, number][] {
  return Object.entries(countWords(text))
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
    .slice(0, n);
}
'''

TS_TESTS = '''import { test } from "node:test";
import assert from "node:assert/strict";
import { countWords, topWords } from "./wordfreq.ts";

test("counts are case-insensitive", () => {
  assert.deepEqual(countWords("The the THE"), { the: 3 });
});

test("punctuation is ignored", () => {
  assert.deepEqual(countWords("hi, hi!"), { hi: 2 });
});

test("top words order by count then word", () => {
  assert.deepEqual(topWords("b a b c a b", 2), [["b", 3], ["a", 2]]);
});

test("empty text has no words", () => {
  assert.deepEqual(countWords(""), {});
});
'''

SPEC = {"brief": "A small Python library that counts word frequencies in text and lists the top words.",
        "language": "python", "acceptance": ["case-insensitive", "punctuation ignored", "top words ordered",
                                             "empty text"]}


class Scripted:
    """The model, scripted: replies in order; records every prompt it was sent."""

    def __init__(self, *replies: dict):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str, schema: dict) -> dict:
        self.prompts.append(prompt)
        assert self.replies, f"the pipeline asked the model more than scripted; last prompt: {prompt[:300]}"
        return self.replies.pop(0)


def files(**kw) -> dict:
    return {"content": kw["content"]}


@pytest.fixture
def dirs():
    d = fc.make_run_dirs()
    yield d
    import shutil
    shutil.rmtree(d.root, ignore_errors=True)


@pytest.fixture(autouse=True)
def private_lane(tmp_path, monkeypatch):
    monkeypatch.setenv("SPIKE_LANE_DIR", str(tmp_path / "lane"))
    monkeypatch.delenv("SPIKE_LANE_HOLDER", raising=False)


def py(dirs, code: str, timeout: float = 30):
    (dirs.work / "probe.py").write_text(code)
    return fc.run_sandboxed([sys.executable, "probe.py"], dirs, timeout=timeout)


# --- the sandbox: generated code may not read secrets, write outside, or reach the network ---

def test_sandboxed_code_cannot_read_a_planted_secret(dirs, tmp_path):
    secret = tmp_path / "secrets" / "token.txt"
    secret.parent.mkdir()
    secret.write_text("sk-planted-secret")
    r = py(dirs, f"print(open({str(secret)!r}).read())")
    assert r.rc != 0 and "sk-planted-secret" not in r.out
    assert "Operation not permitted" in r.out


def test_sandboxed_code_cannot_read_the_home_folder(dirs):
    home = Path.home()
    for target in (home, home / ".ssh", home / ".openclaw", home / ".claude", home / "Projects",
                   home / "Library" / "Keychains"):
        r = py(dirs, f"import os; print(sorted(os.listdir({str(target)!r})))")
        assert r.rc != 0, f"listed {target}: {r.out[-300:]}"
    if (home / ".gitconfig").exists():
        r = py(dirs, f"print(open({str(home / '.gitconfig')!r}).read())")
        assert r.rc != 0 and "Operation not permitted" in r.out


def test_sandboxed_code_cannot_write_outside_its_folder(dirs, tmp_path):
    escape = tmp_path / "escape.txt"
    r = py(dirs, f"open({str(escape)!r}, 'w').write('out')")
    assert r.rc != 0 and not escape.exists()
    r = py(dirs, "open('inside.txt', 'w').write('in'); import tempfile; tempfile.NamedTemporaryFile().write(b'x')")
    assert r.rc == 0, r.out
    assert (dirs.work / "inside.txt").read_text() == "in"


def test_sandboxed_code_cannot_open_a_socket(dirs):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(0.5)
    port = srv.getsockname()[1]
    try:
        r = py(dirs, f"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=3); print('CONN' + 'ECTED')")
        assert r.rc != 0 and "CONNECTED" not in r.out
        with pytest.raises(socket.timeout):
            srv.accept()                                   # nothing ever reached the listener
        r = py(dirs, "import socket; socket.create_connection(('1.1.1.1', 80), timeout=3); print('CONN' + 'ECTED')")
        assert r.rc != 0 and "CONNECTED" not in r.out
    finally:
        srv.close()


def test_sandboxed_code_gets_a_scrubbed_environment(dirs, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_should_not_leak")
    r = py(dirs, "import os, json; print(json.dumps(dict(os.environ)))")
    assert r.rc == 0, r.out
    env = json.loads(r.out.strip().splitlines()[-1])
    assert "GITHUB_TOKEN" not in env and not any("TOKEN" in k or "KEY" in k for k in env)
    assert env["HOME"] == str(dirs.work)
    assert env["TMPDIR"].startswith(str(dirs.tmp))


def test_a_runaway_is_killed_with_its_whole_process_group(dirs):
    t0 = time.monotonic()
    r = py(dirs, "import subprocess, sys, time\n"
                 "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                 "open('child.pid', 'w').write(str(p.pid))\n"
                 "time.sleep(60)\n", timeout=3)
    assert r.timed_out and time.monotonic() - t0 < 20
    pid = int((dirs.work / "child.pid").read_text())
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


# --- running the tests, for real, in the sandbox ------------------------------------------------

def write(dirs, **named):
    for name, src in named.items():
        (dirs.work / name.replace("__", ".")).write_text(src)


def test_run_tests_counts_a_green_python_suite(dirs):
    write(dirs, wordfreq__py=GOOD_IMPL, test_wordfreq__py=GOOD_TESTS)
    r = fc.run_tests("python", dirs, "test_wordfreq.py")
    assert (r.passed, r.failed, r.errors, r.collected) == (4, 0, 0, True), r.output


def test_run_tests_reports_failures_and_collection_errors(dirs):
    write(dirs, wordfreq__py=BUGGY_IMPL, test_wordfreq__py=GOOD_TESTS)
    r = fc.run_tests("python", dirs, "test_wordfreq.py")
    assert r.collected and r.failed == 1 and r.passed == 3
    assert "test_counts_are_case_insensitive" in r.output
    write(dirs, wordfreq__py="def count_words(:\n")
    r = fc.run_tests("python", dirs, "test_wordfreq.py")
    assert not r.collected and r.passed == 0


def test_run_tests_runs_typescript_with_node_type_stripping(dirs):
    write(dirs, wordfreq__ts=TS_IMPL, **{"wordfreq__test__ts": TS_TESTS})
    r = fc.run_tests("typescript", dirs, "wordfreq.test.ts")
    assert (r.passed, r.failed, r.collected) == (4, 0, True), r.output
    write(dirs, wordfreq__ts=TS_IMPL.replace("toLowerCase()", "toString()"))
    r = fc.run_tests("typescript", dirs, "wordfreq.test.ts")
    assert (r.passed, r.failed, r.collected) == (3, 1, True), r.output


# --- the test-quality gate (fails closed) --------------------------------------------------------

def test_a_good_suite_passes_the_quality_gate():
    assert fc.quality_problems("python", GOOD_TESTS, "wordfreq") == []
    assert fc.quality_problems("typescript", TS_TESTS, "wordfreq") == []


@pytest.mark.parametrize("bad, why", [
    (GOOD_TESTS.replace('assert count_words("") == {}', "assert True"), "trivial"),
    (GOOD_TESTS.replace('assert count_words("") == {}', "count_words('')"), "no assert"),
    (GOOD_TESTS.replace('assert count_words("") == {}', "assert 1 == 1"), "constant compare"),
    (GOOD_TESTS.split("def test_empty")[0], "three tests"),
    (GOOD_TESTS.replace("from wordfreq import count_words, top_words",
                        "def count_words(t): return {}\ndef top_words(t, n): return []"), "no import"),
])
def test_the_quality_gate_rejects_weak_python_suites(bad, why):
    assert fc.quality_problems("python", bad, "wordfreq"), why


def test_the_quality_gate_rejects_weak_typescript_suites():
    trivial = TS_TESTS.replace('assert.deepEqual(countWords(""), {});', "assert.ok(true);")
    assert fc.quality_problems("typescript", trivial, "wordfreq")
    no_import = TS_TESTS.replace('import { countWords, topWords } from "./wordfreq.ts";', "")
    assert fc.quality_problems("typescript", no_import, "wordfreq")
    three = TS_TESTS.split('test("empty')[0]
    assert fc.quality_problems("typescript", three, "wordfreq")


def test_the_stub_keeps_the_api_but_does_nothing():
    stub = fc.stub_source("python", GOOD_IMPL)
    ns: dict = {}
    exec(compile(stub, "stub.py", "exec"), ns)
    assert callable(ns["count_words"]) and callable(ns["top_words"])
    with pytest.raises(NotImplementedError):
        ns["count_words"]("a b")
    ts = fc.stub_source("typescript", TS_IMPL)
    assert "export function countWords" in ts and "export function topWords" in ts and "toLowerCase" not in ts


def test_red_check_requires_the_suite_to_fail_against_a_stub():
    ok, run = fc.red_check("python", {"wordfreq.py": GOOD_IMPL, "test_wordfreq.py": GOOD_TESTS},
                           "wordfreq.py", "test_wordfreq.py")
    assert ok and run.failed == 4 and run.passed == 0
    ok, run = fc.red_check("python", {"wordfreq.py": GOOD_IMPL, "test_wordfreq.py": STUB_PASSING_TESTS},
                           "wordfreq.py", "test_wordfreq.py")
    assert not ok and run.passed == 4
    ok, _ = fc.red_check("typescript", {"wordfreq.ts": TS_IMPL, "wordfreq.test.ts": TS_TESTS},
                         "wordfreq.ts", "wordfreq.test.ts")
    assert ok


# --- the pipeline, with the model scripted ----------------------------------------------------------

def deliverable(res) -> Path:
    assert res["ok"] is True, res
    return Path(res["dir"])


def test_a_python_brief_becomes_a_tested_folder(tmp_path):
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content=GOOD_IMPL), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    d = deliverable(res)
    assert d.is_absolute() and d.parent == (tmp_path / "out").resolve()
    assert sorted(res["files"]) == [".gitignore", "LICENSE", "README.md", "test_wordfreq.py", "wordfreq.py"]
    assert sorted(str(p.relative_to(d)) for p in d.rglob("*")) == sorted(res["files"])   # nothing else
    assert (d / "wordfreq.py").read_text() == GOOD_IMPL and (d / "test_wordfreq.py").read_text() == GOOD_TESTS
    assert res["tests"] == "4 passed"
    assert "the commissioning buyer" in (d / "LICENSE").read_text() and "MIT" in (d / "LICENSE").read_text()
    assert "__pycache__" in (d / ".gitignore").read_text()
    assert "pytest" in (d / "README.md").read_text()
    assert res["summary"] and "\n" not in res["summary"]
    assert res["engines"] == [{"engine": "coder", "license": "apache-2.0", "commercial": True,
                               "weights": fc.ENGINE["weights"]}]
    assert isinstance(res["machine_minutes"], float)
    assert all(n in model.prompts[1] for n in [t["name"] for t in PLAN["tests"]])   # named tests asked for
    assert SPEC["acceptance"][0] in model.prompts[0]


def test_a_failing_implementation_is_repaired_and_the_tests_are_left_alone(tmp_path):
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content=BUGGY_IMPL), files(content=GOOD_IMPL),
                     files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    d = deliverable(res)
    assert (d / "test_wordfreq.py").read_text() == GOOD_TESTS
    assert res["repair_rounds"] == 1
    assert "test_counts_are_case_insensitive" in model.prompts[3]      # the failure went back to the model
    assert BUGGY_IMPL in model.prompts[3]


def test_it_gives_up_after_four_repair_rounds(tmp_path):
    # impl, repair 1, then the stuck-test judge keeps the tests, then repairs 2-4
    model = Scripted(PLAN, files(content=GOOD_TESTS), *[files(content=BUGGY_IMPL)] * 2,
                     files(content=GOOD_TESTS), *[files(content=BUGGY_IMPL)] * 3)
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is False and "4 repair" in res["error"]
    assert not model.replies


def test_tests_that_do_not_parse_are_regenerated_once(tmp_path):
    model = Scripted(PLAN, files(content="def test_x(:\n"), files(content=GOOD_IMPL), files(content=GOOD_TESTS),
                     files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert deliverable(res) and res["tests"] == "4 passed"
    model = Scripted(PLAN, files(content="def test_x(:\n"), files(content=GOOD_IMPL), files(content="def y(:\n"))
    res = fc.fulfil_code(SPEC, tmp_path / "out2", generate=model, builds=1)
    assert res["ok"] is False and "parse" in res["error"]


def test_a_suite_that_passes_against_a_stub_is_rejected(tmp_path):
    model = Scripted(PLAN, files(content=STUB_PASSING_TESTS), files(content=GOOD_IMPL), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is False and "stub" in res["error"]
    assert not (tmp_path / "out" / "wordfreq").exists()


def test_a_trivial_suite_is_rejected(tmp_path):
    weak = GOOD_TESTS.replace('assert count_words("") == {}', "assert True")
    model = Scripted(PLAN, files(content=weak), files(content=GOOD_IMPL), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is False and "quality" in res["error"]


def test_a_non_stdlib_import_is_sent_back_for_repair(tmp_path):
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content="import requests\n" + GOOD_IMPL),
                     files(content=GOOD_IMPL), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    assert deliverable(res) and res["repair_rounds"] == 1
    assert "requests" in model.prompts[3]


def test_a_typescript_brief_becomes_a_tested_folder(tmp_path):
    model = Scripted(TS_PLAN, files(content=TS_TESTS), files(content=TS_IMPL), files(content=README))
    res = fc.fulfil_code({**SPEC, "language": "typescript"}, tmp_path / "out", generate=model)
    d = deliverable(res)
    assert sorted(res["files"]) == [".gitignore", "LICENSE", "README.md", "package.json",
                                    "wordfreq.test.ts", "wordfreq.ts"]
    assert res["tests"] == "4 passed"
    assert json.loads((d / "package.json").read_text())["dependencies"] == {}


@pytest.mark.parametrize("spec", [
    {"language": "python"},
    {"brief": "x", "language": "python"},
    {"brief": "A word counter library for text", "language": "rust"},
    {"brief": "A word counter library for text", "language": "python", "acceptance": "not a list"},
    {"brief": "A word counter library for text", "language": "python", "name": "../escape"},
])
def test_bad_specs_are_refused(spec, tmp_path):
    with pytest.raises(fc.SpecError):
        fc.fulfil_code(spec, tmp_path / "out", generate=Scripted())


# --- the model call itself -------------------------------------------------------------------------

class FakeOllama(http.server.BaseHTTPRequestHandler):
    replies: list = []
    bodies: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.bodies.append(body)
        reply = FakeOllama.replies.pop(0)
        text = json.dumps(reply) if "format" in body else f"```\n{reply['content']}```\n"   # files come back raw
        out = json.dumps({"model": body["model"], "response": text, "done": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def fake_ollama(monkeypatch):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    FakeOllama.replies, FakeOllama.bodies = [], []
    host = f"http://127.0.0.1:{srv.server_address[1]}"
    monkeypatch.setenv("OLLAMA_HOST", host)
    yield host
    srv.shutdown()


def test_the_model_call_is_local_gemma_without_thinking(fake_ollama):
    FakeOllama.replies = [{"content": "x = 1\n"}]
    assert fc.ollama_generate("write x", {"type": "object"}) == {"content": "x = 1\n"}
    body = FakeOllama.bodies[0]
    assert body["model"] == "gemma4:26b" and body["think"] is False and body["stream"] is False
    assert body["options"]["temperature"] <= 0.3 and body["format"] == {"type": "object"}


class FakeOllamaText(FakeOllama):
    """Answers a file request (no format) with raw text, as gemma does: a fenced block, then stop-token spam."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.bodies.append(body)
        text = FakeOllama.replies.pop(0)
        out = json.dumps({"model": body["model"], "response": text, "done": True}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def test_a_file_comes_back_as_raw_text_not_json_escaped(monkeypatch):
    """JSON-escaped code made gemma write real newlines inside string literals (live, 2026-12-17)."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaText)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{srv.server_address[1]}")
    src = 'def f():\n    return "a\\nb"\n'
    FakeOllama.replies, FakeOllama.bodies = [f"Here it is:\n```python\n{src}```\n<end_of_turn>\n<eos><eos>"], []
    try:
        reply = fc.ollama_generate("write f", None)
    finally:
        srv.shutdown()
    assert "format" not in FakeOllama.bodies[0] and FakeOllama.bodies[0]["think"] is False
    assert "<eos>" not in reply["content"] and "<end_of_turn>" not in reply["content"]
    assert fc.extract_code(reply["content"]) == src
    assert fc.extract_code("```markdown\n# Title\n\n```bash\nrun\n```\n```") == "# Title\n\n```bash\nrun\n```\n"


def test_the_model_call_refuses_a_remote_host(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "https://ollama.example.com")
    with pytest.raises(RuntimeError, match="local"):
        fc.ollama_generate("write x", {"type": "object"})


# --- the CLI: one JSON line on stdout ----------------------------------------------------------------

def cli(tmp_path, spec, env_extra=None):
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(json.dumps(spec))
    env = {**os.environ, "SPIKE_LANE_DIR": str(tmp_path / "lane"), **(env_extra or {})}
    env.pop("SPIKE_LANE_HOLDER", None)
    r = subprocess.run([str(FULFIL), "code", "--spec", str(spec_file), "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, env=env, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    assert lines, r.stderr[-500:]
    return r.returncode, json.loads(lines[-1])


def test_cli_makes_the_deliverable_and_prints_its_json(tmp_path, fake_ollama):
    FakeOllama.replies = [PLAN, {"content": GOOD_TESTS}, {"content": GOOD_IMPL}, {"content": README}]
    rc, res = cli(tmp_path, SPEC, {"OLLAMA_HOST": fake_ollama})
    assert rc == 0 and res["ok"] is True and res["tests"] == "4 passed"
    assert Path(res["dir"]).is_dir()


def test_cli_bad_spec_is_one_json_line_and_exit_2(tmp_path):
    rc, res = cli(tmp_path, {"language": "python"})
    assert rc == 2 and res["ok"] is False and "brief" in res["error"]


def test_cli_unreachable_model_is_a_json_failure_not_a_traceback(tmp_path):
    rc, res = cli(tmp_path, SPEC, {"OLLAMA_HOST": "http://127.0.0.1:9"})
    assert rc == 1 and res["ok"] is False and "Ollama" in res["error"]


def test_an_unexpected_error_is_a_json_failure_not_a_traceback(tmp_path):
    def broken(prompt, schema):
        raise KeyError("surprise")
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=broken)
    assert res["ok"] is False and "surprise" in res["error"]


# --- the test interpreter (live 2026-12-17: under launchd the venv lives under /Users, which the
# sandbox blocks, so every run died with PermissionError on pyvenv.cfg and burned 4 repair rounds) ---

def test_a_test_python_in_a_blocked_folder_still_runs_in_the_sandbox(dirs, tmp_path, monkeypatch):
    venv = tmp_path / "code-venv"                  # tmp_path is under /private/var/folders: read-denied
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    monkeypatch.setenv("SPIKE_CODE_PYTHON", str(venv / "bin" / "python"))
    assert fc.test_python_cmd()[0] == str(venv / "bin" / "python")
    write(dirs, wordfreq__py=GOOD_IMPL, test_wordfreq__py=GOOD_TESTS)
    r = fc.run_tests("python", dirs, "test_wordfreq.py")
    assert (r.passed, r.failed, r.collected) == (4, 0, True), r.output


def test_the_sandbox_reads_only_the_interpreter_not_its_neighbours(dirs, tmp_path, monkeypatch):
    venv = tmp_path / "code-venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], check=True)
    (tmp_path / "secret.txt").write_text("s3cret")
    monkeypatch.setenv("SPIKE_CODE_PYTHON", str(venv / "bin" / "python"))
    (dirs.work / "probe.py").write_text(f"print(open({str(tmp_path / 'secret.txt')!r}).read())")
    r = fc.run_sandboxed([*fc.test_python_cmd()[:1], "probe.py"], dirs)
    assert r.rc != 0 and "s3cret" not in r.out


def test_a_broken_test_python_stops_the_run_before_any_model_call(tmp_path, monkeypatch):
    monkeypatch.setenv("SPIKE_CODE_PYTHON", str(tmp_path / "missing" / "bin" / "python"))
    model = Scripted()
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    assert res["ok"] is False and "test environment" in res["error"] and model.prompts == []


# --- the entry point: the tests call functions, so Spike itself starts the CLI the way a buyer would ---

CLI_MAIN = '''

def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="top words")
    ap.add_argument("text")
    a = ap.parse_args(argv)
    for w, c in top_words(a.text, 10):
        print(w, c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
CLI_IMPL = GOOD_IMPL + CLI_MAIN
BROKEN_ENTRY = GOOD_IMPL + CLI_MAIN.replace("raise SystemExit(main())", "raise SystemExit(mian())")


def test_a_cli_whose_entry_point_crashes_is_sent_back_for_repair(tmp_path):
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content=BROKEN_ENTRY),
                     files(content=CLI_IMPL), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    d = deliverable(res)
    assert res["repair_rounds"] == 1 and "mian" in model.prompts[3]          # the crash went to the repair
    assert (d / "wordfreq.py").read_text() == CLI_IMPL


def test_the_entry_point_check_runs_in_the_sandbox_and_passes_a_good_cli(dirs):
    (dirs.work / "wordfreq.py").write_text(CLI_IMPL)
    assert fc.entry_problem("python", dirs, "wordfreq.py") is None
    (dirs.work / "wordfreq.py").write_text(BROKEN_ENTRY)
    assert "mian" in fc.entry_problem("python", dirs, "wordfreq.py")


def test_a_library_without_an_entry_point_is_not_run(dirs):
    (dirs.work / "wordfreq.py").write_text(GOOD_IMPL)
    assert fc.entry_problem("python", dirs, "wordfreq.py") is None


# --- a mistake inside a test is the test's fault (live 2026-12-17: 4 of 18 csv2json runs died
# repairing correct code against `capsys.readouterray()`) ---

TYPO_TESTS = GOOD_TESTS + '''

def test_output_is_printed(capsys):
    print("x")
    assert capsys.readouterray().out == "x\\n"
'''


def test_a_test_that_misuses_pytest_is_regenerated_not_blamed_on_the_code(tmp_path):
    model = Scripted(PLAN, files(content=TYPO_TESTS), files(content=GOOD_IMPL),
                     files(content=GOOD_TESTS), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    d = deliverable(res)
    assert res["repair_rounds"] == 0
    assert (d / "test_wordfreq.py").read_text() == GOOD_TESTS
    fix = model.prompts[3]                       # a targeted fix of the TEST, carrying the real error
    assert "readouterray" in fix and "test_output_is_printed" in fix and "wordfreq.py" in fix


def test_a_test_fix_is_tried_twice_at_most(tmp_path):
    model = Scripted(PLAN, files(content=TYPO_TESTS), files(content=GOOD_IMPL),
                     files(content=TYPO_TESTS), files(content=TYPO_TESTS))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is False and "test" in res["error"] and len(model.prompts) == 5


def test_the_test_prompt_says_how_to_compare_printed_output():
    job = fc.check_spec(SPEC)
    p = fc.tests_prompt(job, fc.make_plan(job, Scripted(PLAN)))
    assert "out, err = capsys.readouterr()" in p and "splitlines()" in p and "never compare printed" in p.lower()


@pytest.mark.parametrize("output,fault", [
    ("test_wordfreq.py:22: in test_x\n    err = capsys.readouterray().err\nE   AttributeError: 'CaptureFixture' object has no attribute 'readouterray'", True),
    ("test_wordfreq.py:9: in test_x\n    assert helper(1)\nE   NameError: name 'helper' is not defined", True),
    ("test_wordfreq.py:5: in test_x\n    assert top_words('a', 1)\nwordfreq.py:3: in top_words\n    return foo\nE   NameError: name 'foo' is not defined", False),
    ("test_wordfreq.py:5: in test_x\n    wordfreq.nope()\nE   AttributeError: module 'wordfreq' has no attribute 'nope'", False),
    ("test_wordfreq.py:5: in test_x\n    assert top_words('a', 1) == []\nE   AssertionError: assert [('a', 1)] == []", False),
])
def test_test_side_errors_are_told_apart_from_code_errors(output, fault):
    assert fc.test_side_error(output, "test_wordfreq.py", "wordfreq") is fault


# --- whole fresh builds: one build succeeds ~60-75% of the time live, and failures are independent ---

def test_a_failed_build_is_retried_from_a_fresh_plan(tmp_path):
    model = Scripted(PLAN, files(content=TYPO_TESTS), files(content=GOOD_IMPL),     # build 1: tests
                     files(content=TYPO_TESTS), files(content=TYPO_TESTS),          # stay broken
                     PLAN, files(content=GOOD_TESTS), files(content=GOOD_IMPL), files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    assert deliverable(res) and res["builds"] == 2


def test_builds_stop_after_three(tmp_path):
    bad = [PLAN, files(content=TYPO_TESTS), files(content=GOOD_IMPL), files(content=TYPO_TESTS),
           files(content=TYPO_TESTS)]
    model = Scripted(*(bad * 3))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model)
    assert res["ok"] is False and "3 builds" in res["error"] and model.replies == []


# --- Ollama sometimes answers 500 mid-generation (live 2026-12-17, also seen Jun-Aug): retry it ---

class Flaky500(http.server.BaseHTTPRequestHandler):
    fails = 0
    calls = 0

    def log_message(self, *a):
        pass

    prompts: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        type(self).prompts.append(body["prompt"])
        type(self).calls += 1
        if type(self).calls <= type(self).fails:
            self.send_response(500)
            self.end_headers()
            return
        out = json.dumps({"response": "```python\nx = 1\n```"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


@pytest.mark.parametrize("fails,ok", [(1, True), (2, True), (3, False)])
def test_a_transient_ollama_500_is_retried(monkeypatch, fails, ok):
    Flaky500.fails, Flaky500.calls = fails, 0
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Flaky500)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(fc.time, "sleep", lambda s: None)
    try:
        if ok:
            assert "x = 1" in fc.ollama_generate("p", None)["content"] and Flaky500.calls == fails + 1
        else:
            with pytest.raises(fc.ModelError, match="500"):
                fc.ollama_generate("p", None)
    finally:
        srv.shutdown()


# --- a repair never makes things worse: an unparseable or API-dropping reply is discarded ---
# (live 2026-12-17: repairs that left syntax errors became the base for the next repair, and runs
# drifted into 300-line files that no longer parsed)

BROKEN_SYNTAX = GOOD_IMPL.replace("def top_words(", "def top_words(((")
DROPS_API = GOOD_IMPL.split("def top_words(")[0]


@pytest.mark.parametrize("bad,why", [(BROKEN_SYNTAX, "does not parse"), (DROPS_API, "top_words")])
def test_a_bad_repair_is_discarded_and_the_next_repair_starts_from_the_last_good_module(tmp_path, bad, why):
    # the rejected repair leaves the same failure twice, so the stuck-test judge (kept) comes first
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content=BUGGY_IMPL),
                     files(content=bad), files(content=GOOD_TESTS), files(content=GOOD_IMPL),
                     files(content=README))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert deliverable(res)
    second_repair = model.prompts[5]
    assert BUGGY_IMPL.strip() in second_repair and bad.strip() not in second_repair
    assert "rejected" in second_repair and why in second_repair



def test_a_retry_after_a_500_cannot_reuse_ollamas_prompt_cache(monkeypatch):
    """Live 2026-12-17: every 500 came 2-3 s in, right after Ollama restored a cached context
    checkpoint for a near-identical prompt. A retry must not take that path again."""
    Flaky500.fails, Flaky500.calls, Flaky500.prompts = 2, 0, []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Flaky500)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setattr(fc.time, "sleep", lambda s: None)
    try:
        fc.ollama_generate("TASK: the same long prompt", None)
    finally:
        srv.shutdown()
    first, *retries = Flaky500.prompts
    assert first == "TASK: the same long prompt"
    assert len(set(Flaky500.prompts)) == 3                      # each retry starts differently
    assert all(r.endswith("TASK: the same long prompt") for r in retries)


# --- a test that keeps failing the same way may itself be wrong (live 2026-12-17: a test expected
# line 2 of indent-4 JSON to be '    "a": "1"', but json.dumps gives '    {'; four code repairs
# against it each ballooned into unparseable files) ---

WRONG_EXPECTATION = GOOD_TESTS.replace('== [("b", 3), ("a", 2)]', '== [("b", 3), ("a", 3)]')


def test_a_test_stuck_on_a_wrong_expectation_is_adjudicated_and_corrected(tmp_path):
    model = Scripted(PLAN, files(content=WRONG_EXPECTATION), files(content=GOOD_IMPL),
                     files(content=GOOD_IMPL),                        # repair 1: code was right already
                     files(content=GOOD_TESTS), files(content=README))  # adjudication fixes the test
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    d = deliverable(res)
    judge = model.prompts[4]
    assert "test_top_words_orders_by_count_then_word" in judge and "same way" in judge
    assert (d / "test_wordfreq.py").read_text() == GOOD_TESTS


def test_an_adjudication_that_keeps_the_test_goes_back_to_code_repairs(tmp_path):
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content=BUGGY_IMPL),
                     files(content=BUGGY_IMPL),                        # repair 1: same failure
                     files(content=GOOD_TESTS),                        # judge: the test is right
                     files(content=GOOD_IMPL), files(content=README))  # repair 2 fixes the code
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert "same way" in model.prompts[4]                               # the judge was asked
    assert deliverable(res) and model.prompts[5].startswith("TASK: fix the module")


def test_adjudication_cannot_gut_a_test(tmp_path):
    gutted = WRONG_EXPECTATION.replace('assert top_words("b a b c a b", 2) == [("b", 3), ("a", 3)]',
                                       'assert top_words("b a b c a b", 2) is not None')
    model = Scripted(PLAN, files(content=WRONG_EXPECTATION), files(content=GOOD_IMPL),
                     files(content=GOOD_IMPL), files(content=gutted),
                     files(content=GOOD_IMPL), files(content=GOOD_IMPL), files(content=GOOD_IMPL))
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=model, builds=1)
    assert "same way" in model.prompts[4]                               # the judge was asked
    assert "is not None" not in model.prompts[5]                        # its gutted test was refused
    assert res["ok"] is False


def test_an_ollama_hiccup_that_outlasts_its_retries_costs_one_build_not_the_job(tmp_path):
    scripted = Scripted(PLAN, PLAN, files(content=GOOD_TESTS), files(content=GOOD_IMPL), files(content=README))
    calls = {"n": 0}

    def gen(prompt, schema):
        calls["n"] += 1
        if calls["n"] == 2:                                    # build 1 dies mid-way on a 5xx
            raise fc.OllamaHiccup("Ollama answered 500 three times")
        return scripted(prompt, schema)

    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=gen)
    assert res["ok"] is True and res["builds"] == 2


def test_an_unreachable_ollama_still_stops_the_job_at_once(tmp_path):
    def gen(prompt, schema):
        raise fc.ModelError("could not reach Ollama at http://127.0.0.1:9")
    res = fc.fulfil_code(SPEC, tmp_path / "out", generate=gen)
    assert res["ok"] is False and "could not reach" in res["error"]


# --- a CLI prints what its tests saw (live 2026-12-17: ts3 wordfreq passed 4 tests that collected
# io.out calls as lines, but the entry wired io.out to process.stdout.write and printed one run-on line) ---

TS_ENTRY_WRITE = TS_IMPL + '''
if (import.meta.main) {
  process.exitCode = main(process.argv.slice(2), { out: (s) => process.stdout.write(s), err: (s) => process.stderr.write(s) });
}
'''
TS_ENTRY_LOG = TS_IMPL + '''
if (import.meta.main) {
  process.exitCode = main(process.argv.slice(2), { out: (line) => console.log(line), err: (line) => console.error(line) });
}
'''


def test_a_typescript_module_that_bypasses_console_log_is_sent_back():
    probs = fc.impl_problems("typescript", TS_ENTRY_WRITE, "wordfreq")
    assert any("process.stdout.write" in p and "console.log" in p for p in probs)


def test_a_typescript_module_that_prints_lines_with_console_log_passes():
    assert fc.impl_problems("typescript", TS_ENTRY_LOG, "wordfreq") == []


def test_typescript_prompts_agree_that_io_out_takes_one_line():
    job = fc.check_spec({**SPEC, "language": "typescript"})
    plan = fc.make_plan(job, Scripted(TS_PLAN))
    tp = fc.tests_prompt(job, plan)
    assert "one line" in tp and "without a trailing newline" in tp
    rules = fc.IMPL_RULES["typescript"]
    assert "console.log(line)" in rules and "process.stdout.write" not in rules.replace("never process.stdout.write", "")


def test_a_typescript_suite_with_a_bad_import_fails_the_quality_gate():
    # live 2026-12-17: `import assert from "annot/strict"` failed to load, and 4 repairs of correct code followed
    garbled = TS_TESTS.replace('"node:assert/strict"', '"annot/strict"')
    probs = fc.quality_problems("typescript", garbled, "wordfreq")
    assert any("annot/strict" in p for p in probs)


# --- an import written inside a test body (live 2026-12-17: 2 of 5 wordfreq runs lost all 3 builds to
# `import { writeFileSync } from "node:fs";` inside test(...), which never parses) ---

NESTED_IMPORT_TESTS = TS_TESTS.replace(
    'test("punctuation is ignored", () => {\n',
    'test("punctuation is ignored", () => {\n  import { writeFileSync } from "node:fs";\n')


def test_an_import_inside_a_test_body_is_hoisted_to_the_top():
    out = fc.hoist_imports(NESTED_IMPORT_TESTS)
    lines = out.splitlines()
    assert 'import { writeFileSync } from "node:fs";' in lines[:4]
    assert "  import" not in out
    assert out.replace('import { writeFileSync } from "node:fs";\n', "", 1) == TS_TESTS


def test_hoisting_leaves_a_suite_without_nested_imports_untouched():
    assert fc.hoist_imports(TS_TESTS) == TS_TESTS


def test_a_typescript_suite_with_a_nested_import_builds_without_regenerating(tmp_path):
    model = Scripted(TS_PLAN, files(content=NESTED_IMPORT_TESTS), files(content=TS_IMPL), files(content=README))
    res = fc.fulfil_code({**SPEC, "language": "typescript"}, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is True and res["tests"] == "4 passed" and len(model.prompts) == 4


# --- argv is the arguments only (live 2026-12-17: ts29 wired main(process.argv, ...) and its tests passed a
# fake program name first, so the real CLI read its own source as the text file) ---

def test_a_typescript_entry_that_passes_the_whole_process_argv_is_sent_back():
    whole = TS_ENTRY_LOG.replace("process.argv.slice(2)", "process.argv")
    assert any("process.argv.slice(2)" in p for p in fc.impl_problems("typescript", whole, "wordfreq"))


def test_the_typescript_test_prompt_says_argv_has_no_program_name():
    job = fc.check_spec({**SPEC, "language": "typescript"})
    p = fc.tests_prompt(job, fc.make_plan(job, Scripted(TS_PLAN)))
    assert "never includes the program name" in p


# --- a TypeScript test that breaks itself (live 2026-12-17: 2 of 6 wordfreq builds were lost repairing
# correct code while every test died on its own `unlinkSync(tempDir)`, which macOS refuses for a folder) ---

def _tap_failure(error: str, code: str, frame: str) -> str:
    return f"""TAP version 13
# Subtest: counts are case-insensitive
not ok 1 - counts are case-insensitive
  ---
  duration_ms: 5.1
  type: 'test'
  location: '/T/spike-code-x/work/wordfreq.test.ts:8:1'
  failureType: 'testCodeFailure'
  error: "{error}"
  code: '{code}'
  stack: |-
    unlinkSync (node:fs:2439:11)
    {frame}
    Test.runInAsyncScope (node:async_hooks:226:14)
  ...
1..1
# pass 0
# fail 1
"""


TS_SELF_BROKEN = _tap_failure("EPERM: operation not permitted, unlink '/T/spike-code-x/tmp/t-oxFc7U'", "EPERM",
                              "TestContext.<anonymous> (file:///T/spike-code-x/work/wordfreq.test.ts:30:3)")


def test_a_typescript_error_thrown_by_the_test_itself_is_the_tests_fault():
    assert fc.ts_test_side_error(TS_SELF_BROKEN, "wordfreq.test.ts", "wordfreq.ts") is True


def test_a_failed_typescript_assertion_is_the_codes_fault():
    out = _tap_failure("Expected values to be strictly deep-equal", "ERR_ASSERTION",
                       "TestContext.<anonymous> (file:///T/spike-code-x/work/wordfreq.test.ts:12:10)")
    assert fc.ts_test_side_error(out, "wordfreq.test.ts", "wordfreq.ts") is False


def test_a_typescript_error_raised_inside_the_module_is_the_codes_fault():
    out = _tap_failure("ENOENT: no such file", "ENOENT",
                       "countWords (file:///T/spike-code-x/work/wordfreq.ts:4:9)\n"
                       "    TestContext.<anonymous> (file:///T/spike-code-x/work/wordfreq.test.ts:9:3)")
    assert fc.ts_test_side_error(out, "wordfreq.test.ts", "wordfreq.ts") is False


SELF_BREAKING_TS_TESTS = TS_TESTS.replace(
    'import assert from "node:assert/strict";\n',
    'import assert from "node:assert/strict";\nimport { mkdtempSync, unlinkSync } from "node:fs";\n'
    'import { tmpdir } from "node:os";\nimport { join } from "node:path";\n').replace(
    '  assert.deepEqual(countWords("The the THE"), { the: 3 });\n',
    '  const dir = mkdtempSync(join(tmpdir(), "t-"));\n'
    '  assert.deepEqual(countWords("The the THE"), { the: 3 });\n  unlinkSync(dir);\n')


def test_a_typescript_suite_that_breaks_itself_gets_a_test_fix_not_a_code_repair(tmp_path):
    model = Scripted(TS_PLAN, files(content=SELF_BREAKING_TS_TESTS), files(content=TS_IMPL),
                     files(content=TS_TESTS), files(content=README))
    res = fc.fulfil_code({**SPEC, "language": "typescript"}, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is True and res["repair_rounds"] == 0
    fix = model.prompts[3]
    assert "fix the test file `wordfreq.test.ts`" in fix and "unlink" in fix and "pytest" not in fix


# --- stdlib unittest suites (BotGuild gig dupfind, 2026-12-17: "`python -m unittest` passes using only the
# standard library" is an acceptance criterion; pytest is a pip package) ---

UNITTEST_TESTS = '''import unittest

from wordfreq import count_words, top_words


class TestWordfreq(unittest.TestCase):
    def test_counts_are_case_insensitive(self):
        self.assertEqual(count_words("The the THE"), {"the": 3})

    def test_punctuation_is_ignored(self):
        self.assertEqual(count_words("hi, hi!"), {"hi": 2})

    def test_top_words_orders_by_count_then_word(self):
        self.assertEqual(top_words("b a b c a b", 2), [("b", 3), ("a", 2)])

    def test_empty_text_has_no_words(self):
        self.assertEqual(count_words(""), {})


if __name__ == "__main__":
    unittest.main()
'''
UNITTEST_SPEC = {**SPEC, "tests": "unittest"}


def test_a_python_spec_may_ask_for_stdlib_unittest():
    assert fc.check_spec(SPEC).tests == "pytest"
    assert fc.check_spec(UNITTEST_SPEC).tests == "unittest"
    with pytest.raises(fc.SpecError):
        fc.check_spec({**SPEC, "tests": "nose"})


def test_the_unittest_prompt_asks_for_testcase_and_never_pytest():
    job = fc.check_spec(UNITTEST_SPEC)
    p = fc.tests_prompt(job, fc.make_plan(job, Scripted(PLAN)))
    assert "unittest.TestCase" in p and "redirect_stdout" in p
    assert "capsys" not in p and "tmp_path" not in p and "import pytest" not in p


def test_a_unittest_suite_passes_the_quality_gate():
    assert fc.quality_problems("python", UNITTEST_TESTS, "wordfreq") == []
    hollow = UNITTEST_TESTS.replace('self.assertEqual(count_words(""), {})', 'self.assertTrue(True)')
    assert fc.quality_problems("python", hollow, "wordfreq")


def test_a_unittest_brief_delivers_a_suite_that_python_m_unittest_runs(tmp_path):
    model = Scripted(PLAN, files(content=UNITTEST_TESTS), files(content=GOOD_IMPL), files(content=README))
    res = fc.fulfil_code(UNITTEST_SPEC, tmp_path / "out", generate=model, builds=1)
    d = deliverable(res)
    assert res["tests"] == "4 passed"
    assert "python3 -m unittest" in (d / "README.md").read_text()


def test_a_pytest_style_suite_for_a_unittest_brief_is_sent_back_as_a_test_fix(tmp_path):
    model = Scripted(PLAN, files(content=GOOD_TESTS), files(content=GOOD_IMPL),
                     files(content=UNITTEST_TESTS), files(content=README))
    res = fc.fulfil_code(UNITTEST_SPEC, tmp_path / "out", generate=model, builds=1)
    assert res["ok"] is True and res["repair_rounds"] == 0
    fix = model.prompts[3]
    assert "fix the test file `test_wordfreq.py`" in fix and "python -m unittest" in fix


def test_adjudication_reaches_unittest_methods():
    corrected = UNITTEST_TESTS.replace('{"hi": 2}', '{"hi": 3}')
    assert fc.test_change_rejection("python", UNITTEST_TESTS, corrected, ["test_punctuation_is_ignored"],
                                    GOOD_IMPL, fc.make_plan(fc.check_spec(UNITTEST_SPEC), Scripted(PLAN))) is None
    widened = UNITTEST_TESTS.replace('count_words("hi, hi!")', 'count_words("hi")')
    assert fc.test_change_rejection("python", UNITTEST_TESTS, widened, ["test_empty_text_has_no_words"],
                                    GOOD_IMPL, fc.make_plan(fc.check_spec(UNITTEST_SPEC), Scripted(PLAN)))
