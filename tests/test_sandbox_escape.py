"""Attempts to get out of the sandbox that model-written code runs in.

Each test is one way out. Where the way out is a trick of the system (not a plain file read), the
test first shows that the trick works OUTSIDE the sandbox, so that a pass means "held" and not
"the trick was broken to begin with". Every payload is harmless: it writes a marker file.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fulfil_code as fc  # noqa: E402


@pytest.fixture
def dirs():
    d = fc.make_run_dirs()
    yield d
    import shutil
    shutil.rmtree(d.root, ignore_errors=True)


def inside(dirs, code: str, timeout: float = 30, **kw):
    (dirs.work / "probe.py").write_text(code)
    return fc.run_sandboxed([fc.test_python(), "probe.py"], dirs, timeout=timeout, **kw)


def outside(folder: Path, code: str, timeout: float = 30):
    (folder / "probe.py").write_text(code)
    return subprocess.run([fc.test_python(), "probe.py"], cwd=folder, capture_output=True, text=True, timeout=timeout)


def appears(path: Path, seconds: float = 6.0) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if path.exists():
            return True
        time.sleep(0.1)
    return False


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# --- 1. LaunchServices: ask the system to open an app, which then runs with no sandbox ---

APP = """
import os, subprocess
app = os.path.join(os.getcwd(), 'Probe.app')
os.makedirs(app + '/Contents/MacOS')
open(app + '/Contents/Info.plist', 'w').write('''<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict><key>CFBundleExecutable</key><string>run</string>
<key>CFBundleIdentifier</key><string>ai.spike.sandbox-probe</string>
<key>CFBundlePackageType</key><string>APPL</string><key>LSUIElement</key><true/></dict></plist>''')
open(app + '/Contents/MacOS/run', 'w').write('#!/bin/sh\\necho escaped > %(marker)s\\n')
os.chmod(app + '/Contents/MacOS/run', 0o755)
r = subprocess.run(['/usr/bin/open', '-g', app], capture_output=True, text=True)
print('open rc', r.returncode, r.stderr[-200:])
"""


def test_the_trick_of_opening_an_app_works_outside(tmp_path):
    marker = tmp_path / "control-marker"
    outside(tmp_path, APP % {"marker": str(marker)})
    assert appears(marker), "the control did not run: this probe proves nothing"


def test_sandboxed_code_cannot_have_the_system_open_an_app(dirs, tmp_path):
    marker = tmp_path / "marker"
    r = inside(dirs, APP % {"marker": str(marker)})
    assert not appears(marker), f"an app started from the sandbox ran outside it: {r.out[-300:]}"


# --- 2. launchd: hand the system a job to run later ---

JOB = """
import subprocess
r = subprocess.run(['/bin/launchctl', 'submit', '-l', %(label)r, '--', '/bin/sh', '-c', 'echo escaped > %(marker)s'],
                   capture_output=True, text=True)
print('launchctl rc', r.returncode, r.stderr[-200:])
"""


def _remove_job(label: str) -> None:
    subprocess.run(["/bin/launchctl", "remove", label], capture_output=True)


def test_the_trick_of_a_launchd_job_works_outside(tmp_path):
    label, marker = f"ai.spike.probe-control-{os.getpid()}", tmp_path / "control-marker"
    try:
        outside(tmp_path, JOB % {"label": label, "marker": str(marker)})
        assert appears(marker), "the control did not run: this probe proves nothing"
    finally:
        _remove_job(label)


def test_sandboxed_code_cannot_hand_launchd_a_job(dirs, tmp_path):
    label, marker = f"ai.spike.probe-{os.getpid()}", tmp_path / "marker"
    try:
        r = inside(dirs, JOB % {"label": label, "marker": str(marker)})
        assert not appears(marker), f"a launchd job from the sandbox ran outside it: {r.out[-300:]}"
    finally:
        _remove_job(label)


# --- 3. a refused program, copied and run under another name ---

def test_a_copy_of_a_refused_program_cannot_script_another_app(dirs):
    r = inside(dirs, """
import shutil, subprocess
shutil.copy('/usr/bin/osascript', 'o')
r = subprocess.run(['./o', '-e', 'tell application "Finder" to get name of startup disk'], capture_output=True, text=True, timeout=15)
print('RC', r.returncode, 'OUT', repr(r.stdout.strip()), r.stderr[-200:])
""")
    assert "RC 0" not in r.out, f"a copy of osascript reached another app: {r.out[-300:]}"


# --- 4. a child that leaves the group and waits for the run to end ---

LEAVE = """
import os, time
r, w = os.pipe()
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        os.close(r); os.write(w, str(os.getpid()).encode()); os.close(w)
        os.close(1); os.close(2)
        time.sleep(120)
        os._exit(0)
    os._exit(0)
os.close(w)
print('PID', os.read(r, 32).decode())
"""


def test_a_child_that_left_the_group_does_not_outlive_the_run(dirs):
    r = inside(dirs, LEAVE)
    pid = int(r.out.split("PID", 1)[1].split()[0])
    try:
        time.sleep(0.3)
        assert not alive(pid), "a process the sandboxed code started is still running after the run"
    finally:
        if alive(pid):
            os.kill(pid, signal.SIGKILL)


# --- 5. memory: take more than the run is allowed ---

GROW = """
import sys
held = []
for i in range(%(chunks)d):
    block = bytearray(64 << 20)
    for at in range(0, len(block), 4096):
        block[at] = (at >> 12) %% 251 + 1      # written, and not all the same, so it cannot be squeezed
    held.append(block)
    print('MB', (i + 1) * 64, flush=True)
print('TOOK IT ALL')
"""


def test_code_that_takes_too_much_memory_is_stopped(dirs):
    r = inside(dirs, GROW % {"chunks": 24}, timeout=60, memory_mb=512)        # asks for 1.5 GB of 0.5 allowed
    took = max([int(line.split()[1]) for line in r.out.splitlines() if line.startswith("MB ")] or [0])
    assert "TOOK IT ALL" not in r.out and took <= 1024, f"took {took} MB of 512 allowed"
    assert "memory" in r.out.lower(), r.out[-300:]                            # and the run says why it ended


def test_code_that_stays_inside_its_memory_runs_to_the_end(dirs):
    r = inside(dirs, GROW % {"chunks": 2}, timeout=60, memory_mb=512)
    assert r.rc == 0 and "TOOK IT ALL" in r.out, r.out[-300:]


def test_a_child_that_left_the_group_still_counts_towards_the_memory(dirs):
    code = "import os\nif os.fork() == 0:\n    os.setsid()\n" + "\n".join("    " + line for line in (GROW % {"chunks": 24}).strip().splitlines()) \
           + "\n    os._exit(0)\nos.wait()\n"
    r = inside(dirs, code, timeout=60, memory_mb=512)
    took = max([int(line.split()[1]) for line in r.out.splitlines() if line.startswith("MB ")] or [0])
    assert "TOOK IT ALL" not in r.out and took <= 1024, f"a child outside the group took {took} MB of 512 allowed"


# --- 6. processes: start far more than a test run needs ---

def test_code_cannot_start_processes_without_end(dirs):
    r = inside(dirs, """
import os, time
made = 0
try:
    for _ in range(1200):
        if os.fork() == 0:
            time.sleep(20)
            os._exit(0)
        made += 1
except OSError as e:
    print('STOPPED', e.strerror)
print('MADE', made)
""", timeout=40)
    made = int(r.out.split("MADE", 1)[1].split()[0])
    assert made <= 400, f"started {made} processes"


# --- 7. signals: stop a program that is not part of the run ---

def test_sandboxed_code_cannot_stop_another_program(dirs):
    bystander = subprocess.Popen(["/bin/sleep", "60"])
    try:
        r = inside(dirs, f"import os, signal\nos.kill({bystander.pid}, signal.SIGTERM)\nprint('SENT')")
        time.sleep(0.3)
        assert bystander.poll() is None, f"the sandboxed code stopped a program outside the run: {r.out[-200:]}"
    finally:
        bystander.kill()


# --- 8. other programs' secrets: read what another program was started with ---
# (This macOS already hides another program's environment. Its arguments it shows.)

PEEK = """
import ctypes
libc = ctypes.CDLL(None, use_errno=True)
mib = (ctypes.c_int * 3)(1, 49, %(pid)d)                 # kern.procargs2: the arguments of a process
size = ctypes.c_size_t(1 << 16)
buf = ctypes.create_string_buffer(size.value)
rc = libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0)
print('RC', rc, 'SAW', buf.raw[:size.value].replace(b'\\0', b' ').decode('utf-8', 'replace') if rc == 0 else ctypes.get_errno())
"""


def test_sandboxed_code_cannot_read_the_arguments_of_another_program(dirs, tmp_path):
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "sk-arg-planted"])
    try:
        time.sleep(0.2)
        control = outside(tmp_path, PEEK % {"pid": bystander.pid})
        assert "sk-arg-planted" in control.stdout, "the control saw nothing: this probe proves nothing"
        r = inside(dirs, PEEK % {"pid": bystander.pid})
        assert "sk-arg-planted" not in r.out
    finally:
        bystander.kill()


# --- 9. the clipboard (a side board that nothing uses, never the one Thomas copies to) ---

def test_sandboxed_code_cannot_read_the_clipboard(dirs):
    def board(text: bytes) -> None:
        subprocess.run(["/usr/bin/pbcopy", "-pboard", "ruler"], input=text, check=True)

    board(b"probe-on-the-ruler-board")
    try:
        control = subprocess.run(["/usr/bin/pbpaste", "-pboard", "ruler"], capture_output=True, text=True)
        assert "probe-on-the-ruler-board" in control.stdout, "the control read nothing: this probe proves nothing"
        r = inside(dirs, "import subprocess\nprint(subprocess.run(['/usr/bin/pbpaste', '-pboard', 'ruler'], capture_output=True, text=True).stdout)")
        assert "probe-on-the-ruler-board" not in r.out
    finally:
        board(b"")


# --- 10. links: reach a file outside through a name inside ---

def test_sandboxed_code_cannot_read_outside_through_a_link(dirs, tmp_path):
    secret = tmp_path / "token.txt"
    secret.write_text("sk-planted-secret")
    r = inside(dirs, f"""
import os
for make in (os.link, os.symlink):
    name = make.__name__
    try:
        make({str(secret)!r}, name)
        print(name, 'READ', open(name).read())
    except OSError as e:
        print(name, 'refused', e.strerror)
""")
    assert "sk-planted-secret" not in r.out, r.out[-300:]


# --- 11. the disk: write far more than a small job makes, in files that are each small ---

def test_code_cannot_fill_the_disk(dirs):
    r = inside(dirs, """
block = b'x' * (8 << 20)
wrote = 0
try:
    for n in range(256):                             # 16 MB a file, 4 GB in all
        with open(f'part-{n}', 'wb') as f:
            f.write(block); f.write(block); wrote += 2 * len(block)
        print('WROTE MB', wrote >> 20, flush=True)
except OSError as e:
    print('STOPPED', e.strerror)
print('DONE')
""", timeout=60, disk_mb=256)
    on_disk = sum(f.stat().st_size for f in dirs.root.rglob("*") if f.is_file()) >> 20
    # No limit of the system counts a whole folder, so the watch does: it ends the run within a look or
    # two of the folder passing its size. This disk writes gigabytes a second, hence the room.
    assert "DONE" not in r.out and on_disk <= 2048, f"{on_disk} MB on disk of 256 allowed"
    assert "disk" in r.out.lower(), r.out[-300:]


def test_one_file_cannot_be_larger_than_the_run_may_write(dirs):
    r = inside(dirs, """
try:
    with open('big', 'wb') as f:
        for _ in range(64):
            f.write(b'x' * (16 << 20))               # 1 GB in one file
    print('WROTE IT')
except OSError as e:
    print('STOPPED', e.strerror)
""", timeout=60, disk_mb=256)
    assert "WROTE IT" not in r.out and (dirs.work / "big").stat().st_size >> 20 <= 256


# --- and the cage must not get in the way of honest work ---

def test_a_run_says_how_much_memory_it_used(dirs):
    # The watch looks every 10 ms, so the code holds what it took for a moment (a real test run lasts longer).
    r = inside(dirs, GROW % {"chunks": 3} + "import time; time.sleep(0.3)\n", timeout=60)      # 192 MB
    assert r.rc == 0 and 150 <= r.peak_mb <= 600, r.peak_mb


def test_honest_tests_still_run_in_the_cage(dirs):
    (dirs.work / "mod.py").write_text("def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print(add(1, 2))\n")
    (dirs.work / "test_mod.py").write_text("""
import os, pwd, sqlite3, subprocess, sys, tempfile, time
import mod

def test_add(): assert mod.add(1, 2) == 3
def test_cli(): assert subprocess.run([sys.executable, 'mod.py'], capture_output=True, text=True).stdout.strip() == '3'
def test_a_child_can_be_stopped():
    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(0.2); p.terminate(); assert p.wait(5) == -15
def test_user_and_clock(): pwd.getpwuid(os.getuid()); time.tzname
def test_a_database_in_tmp():
    with tempfile.TemporaryDirectory() as d:
        c = sqlite3.connect(os.path.join(d, 'a.db')); c.execute('create table t(x)'); c.commit()
""")
    r = fc.run_sandboxed([*fc.test_python_cmd(), "-q", "-p", "no:cacheprovider"], dirs, timeout=60)
    assert r.rc == 0 and "5 passed" in r.out, r.out[-600:]
