#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mlc -- a tiny local runner for ML-coding interview practice.

Standard library only (individual problems need numpy / torch).

    python3 mlc.py serve           open the browser interface (problem, editor, tests, hints)
    python3 mlc.py                 list all problems and your progress
    python3 mlc.py start 3         start problem 03 (creates solution.py, starts the clock)
    python3 mlc.py start 3 -o      ...and open it in your editor
    python3 mlc.py next            start the first problem you have not solved yet
    python3 mlc.py test 3          run the tests for problem 03
    python3 mlc.py test 3 -k grad  run only tests whose name contains "grad"
    python3 mlc.py hint 3          reveal the next hint
    python3 mlc.py ref 3           print the reference solution (logged as "peeked")
    python3 mlc.py reset 3         archive your attempt and start again from the empty stub
    python3 mlc.py setup           install numpy and torch into a private environment for this tool
    python3 mlc.py doctor          check that numpy / torch are available

Everything you do is appended to .mlc/log.jsonl so that Claude can see how
each problem went (time, number of runs, which tests failed, hints used).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from pathlib import Path

sys.dont_write_bytecode = True  # keep __pycache__ out of the problem folders

ROOT = Path(__file__).resolve().parent
PROBLEMS = ROOT / "problems"
TUTORIALS = ROOT / "tutorials"
REFERENCE = ROOT / "reference"
STATE = ROOT / ".mlc"
LOG = STATE / "log.jsonl"
LAST_RUN = STATE / "last_run"
RESULT_MARK = "@@MLC_RESULT "
# `setup` puts numpy and torch here, outside the practice folder (which may be synced to iCloud).
VENV = Path.home() / ".mlc-practice" / "venv"

if os.environ.get("MLC_COLOR") is not None:
    USE_COLOR = os.environ["MLC_COLOR"] == "1"
else:
    USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def color(s, code):
    return "\033[%sm%s\033[0m" % (code, s) if USE_COLOR else s


def green(s): return color(s, "32")
def red(s): return color(s, "31")
def yellow(s): return color(s, "33")
def dim(s): return color(s, "2")
def bold(s): return color(s, "1")


ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def width(s):
    s = ANSI_RE.sub("", s)
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


def pad(s, n):
    return s + " " * max(0, n - width(s))


def die(msg):
    print(red(msg))
    sys.exit(1)


# --------------------------------------------------------------------------
# which Python runs the tests
# --------------------------------------------------------------------------

def venv_python():
    for rel in ("bin/python", "Scripts/python.exe"):
        f = VENV / rel
        if f.exists():
            return str(f)
    return None


def test_python():
    """The private environment made by `setup` if it exists, otherwise the Python running this tool."""
    return venv_python() or sys.executable


_env_cache = {}


def env_info(refresh=False):
    """Versions of python / numpy / torch as seen by the Python that runs the tests."""
    py = test_python()
    if refresh or py not in _env_cache:
        code = ("import json, sys\n"
                "try:\n    from importlib import metadata\nexcept ImportError:\n    metadata = None\n"
                "def v(n):\n    try:\n        return metadata.version(n)\n    except Exception:\n        return None\n"
                "print(json.dumps({'python': sys.version.split()[0], 'numpy': v('numpy'), 'torch': v('torch')}))")
        try:
            out = subprocess.check_output([py, "-c", code], universal_newlines=True, timeout=30)
            info = json.loads(out.strip().splitlines()[-1])
        except Exception:
            info = {"python": "?", "numpy": None, "torch": None}
        info["executable"] = py
        info["private_env"] = py != sys.executable
        _env_cache[py] = info
    return _env_cache[py]


def install_packages(emit_line):
    """Create the private environment (if needed) and pip-install numpy and torch into it.

    emit_line(str) receives progress output. Returns True on success."""
    def run(cmd):
        emit_line("$ " + " ".join(cmd))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                universal_newlines=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            line = line.rstrip()
            if line:
                emit_line(line)
        return proc.wait() == 0

    if sys.version_info < (3, 8):
        emit_line("Python %s is too old; install Python 3.10 or newer first." % sys.version.split()[0])
        return False
    if not venv_python():
        emit_line("Creating a private Python environment in %s" % VENV)
        VENV.parent.mkdir(parents=True, exist_ok=True)
        if not run([sys.executable, "-m", "venv", str(VENV)]) or not venv_python():
            emit_line("Could not create the environment with %s." % sys.executable)
            return False
    py = venv_python()
    run([py, "-m", "pip", "install", "--quiet", "--upgrade", "pip"])      # old pips miss newer wheels; not fatal
    import platform
    pkgs = os.environ.get("MLC_SETUP_PACKAGES", "").split() or ["numpy", "torch"]
    if sys.platform == "darwin" and platform.machine() == "x86_64" and "numpy" in pkgs:
        # the last torch built for Intel Macs was compiled against NumPy 1.x
        pkgs[pkgs.index("numpy")] = "numpy<2"
    emit_line("Installing %s (torch is a large download; this can take a few minutes)" % ", ".join(pkgs))
    ok = run([py, "-m", "pip", "install", "--progress-bar", "off"] + pkgs)
    info = env_info(refresh=True)
    if ok:
        emit_line("Done: Python %s, numpy %s, torch %s" % (info["python"], info["numpy"], info["torch"]))
    else:
        emit_line("pip reported an error; the lines above say why.")
    return ok


# --------------------------------------------------------------------------
# problems
# --------------------------------------------------------------------------

def all_problems():
    return sorted(p for p in PROBLEMS.iterdir() if p.is_dir() and re.match(r"\d\d_", p.name))


def all_lessons(prefix="[NT]"):
    return sorted(TUTORIALS.glob(prefix + "[1-9]_*"))


def reference_path(p):
    return p / "reference.py" if p.parent == TUTORIALS else REFERENCE / (p.name + ".py")


def resolve(key):
    """'3', '03', 'kmeans', '03_kmeans' -> problem directory."""
    probs = all_problems()
    key = str(key).strip().rstrip("/").split("/")[-1]
    if re.fullmatch(r"[NT][1-9](?:_.*)?", key, re.I):
        hits = [p for p in all_lessons() if key.lower() in (p.name[:2].lower(), p.name.lower())]
    elif key.isdigit():
        hits = [p for p in probs if int(p.name[:2]) == int(key)]
    else:
        hits = [p for p in probs if p.name == key] or [p for p in probs if key.lower() in p.name.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        die("No problem matches '%s'. Run python3 mlc.py to see the list." % key)
    die("'%s' matches several problems: %s" % (key, ", ".join(p.name for p in hits)))


def meta(pdir):
    """Title + <!-- lib: numpy | minutes: 20 | level: 2 --> from problem.md."""
    m = {"title": pdir.name[3:], "lib": "?", "minutes": 0, "level": 1}
    f = pdir / "problem.md"
    if f.exists():
        text = f.read_text(encoding="utf-8")
        t = re.search(r"^#\s+(.*)$", text, re.M)
        if t:
            m["title"] = re.sub(r"^[NT]?\d+\s*[·.\-]\s*", "", t.group(1)).strip()
        c = re.search(r"<!--(.*?)-->", text, re.S)
        if c:
            for part in c.group(1).split("|"):
                if ":" in part:
                    k, v = part.split(":", 1)
                    m[k.strip()] = v.strip()
    try:
        m["minutes"] = int(m["minutes"])
        m["level"] = int(m["level"])
    except ValueError:
        pass
    return m


# --------------------------------------------------------------------------
# log + derived state
# --------------------------------------------------------------------------

def now():
    return dt.datetime.now().replace(microsecond=0)


def log(event, pid, **kw):
    STATE.mkdir(exist_ok=True)
    rec = {"ts": now().isoformat(), "event": event, "id": pid}
    rec.update(kw)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def fresh():
    return {"started": None, "runs": 0, "last": None, "solved": None, "solve_secs": None,
            "first_try": None, "hints": 0, "peeked": False, "paused_at": None, "break_secs": 0}


def active_seconds(state, at):
    if state["started"] is None:
        return None
    if state["solved"]:
        return state["solve_secs"]
    end = state["paused_at"] or at
    return max(0, int((end - state["started"]).total_seconds()) - state["break_secs"])


def load_state():
    """Replay the log. Per problem: state of the current round + all-time solve count."""
    st = {}
    if not LOG.exists():
        return st
    for line in LOG.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        s = st.setdefault(r.get("id"), dict(fresh(), solves=0, rounds=1))
        ev = r.get("event")
        ts = dt.datetime.fromisoformat(r["ts"])
        if ev == "reset":
            keep = (s["solves"], s["rounds"] + 1)
            s.clear()
            s.update(fresh(), solves=keep[0], rounds=keep[1])
        elif ev == "start":
            if s["started"] is None:
                s["started"] = ts
        elif ev == "pause" and s["started"] and not s["solved"] and not s["paused_at"]:
            s["paused_at"] = ts
        elif ev == "resume" and s["paused_at"]:
            s["break_secs"] += max(0, int((ts - s["paused_at"]).total_seconds()))
            s["paused_at"] = None
        elif ev == "test" and not r.get("partial"):
            s["runs"] += 1
            s["last"] = (r.get("passed", 0), r.get("total", 0))
            if s["solved"] is None and r.get("total") and r.get("passed") == r.get("total"):
                s["solve_secs"] = active_seconds(s, ts)
                s["paused_at"] = None
                s["solved"] = ts
                s["first_try"] = s["runs"] == 1
                s["solves"] += 1
        elif ev == "hint":
            s["hints"] = max(s["hints"], r.get("n", 0))
        elif ev == "ref":
            s["peeked"] = True
    return st


def mmss(secs):
    if secs is None:
        return "-"
    secs = int(secs)
    if secs >= 3600:
        return "%dh%02dm" % (secs // 3600, secs % 3600 // 60)
    return "%d:%02d" % (secs // 60, secs % 60)


def count_questions(pdir):
    f = pdir / "solution.py"
    if not f.exists():
        return 0
    return len(re.findall(r"^\s*#\s*Q\s*[:：]", f.read_text(encoding="utf-8"), re.M))


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_tutorial(args):
    st = load_state()
    title, prefix = ("NumPy", "N") if args.track == "numpy" else ("PyTorch", "T")
    print(bold(title + " tutorial"))
    skill = None
    for p in all_lessons(prefix):
        summary = problem_summary(p, st)
        if summary["skill"] and summary["skill"] != skill:      # lessons are grouped by the skill they train
            skill = summary["skill"]
            print(dim(skill))
        print("%s  %-52s %2d min  %s" % (summary["num"], summary["title"], summary["minutes"], summary["status"]))
    print("Start a lesson with python3 mlc.py start %s1." % prefix)


def cmd_list(args):
    st = load_state()
    rows = [("#", "problem", "lib", "level", "target", "status", "runs", "time", "hints")]
    solved = 0
    for p in all_problems():
        m = meta(p)
        s = st.get(p.name, dict(fresh(), solves=0, rounds=1))
        if s["solved"]:
            status = green("✓ solved") + (green(" (first try)") if s["first_try"] else "")
            solved += 1
        elif s["paused_at"]:
            status = yellow("paused")
        elif s["last"]:
            status = yellow("in progress %d/%d" % s["last"])
        elif s["started"] or (p / "solution.py").exists():
            status = yellow("started")
        else:
            status = dim("not started")
        if s["solves"] > 1 or (s["solves"] == 1 and not s["solved"]):
            status += dim("  solved %dx overall" % s["solves"])
        extra = ""
        if s["peeked"]:
            extra += "  peeked at reference"
        q = count_questions(p)
        if q:
            extra += "  %d open Q" % q
        rows.append((p.name[:2], m["title"], m["lib"], "★" * m["level"],
                     "%dm" % m["minutes"] if m["minutes"] else "-", status + dim(extra),
                     str(s["runs"]) if s["runs"] else "-", mmss(s["solve_secs"]),
                     str(s["hints"]) if s["hints"] else "-"))
    widths = [max(width(r[i]) for r in rows) for i in range(len(rows[0]))]
    for i, r in enumerate(rows):
        line = "  ".join(pad(r[j], widths[j]) for j in range(len(r)))
        print(bold(line) if i == 0 else line)
    print()
    print("Solved %d/%d.   Start a problem: python3 mlc.py start <#>    Next unsolved: python3 mlc.py next" % (solved, len(rows) - 1))
    print("PyTorch tutorial: python3 mlc.py tutorial")
    print("NumPy tutorial: python3 mlc.py tutorial numpy")


def open_in_editor(paths):
    cand = [os.environ.get("MLC_EDITOR"), "cursor", "code"]
    for ed in cand:
        if ed and shutil.which(ed.split()[0]):
            subprocess.Popen(ed.split() + [str(p) for p in paths])
            return
    if sys.platform == "darwin":
        subprocess.Popen(["open"] + [str(p) for p in paths])
    else:
        print(dim("No editor command found (set the MLC_EDITOR environment variable); open the files manually."))


def cmd_start(args):
    p = resolve(args.id)
    sol = p / "solution.py"
    if not sol.exists():
        shutil.copyfile(str(p / "_stub.py"), str(sol))
    st = load_state().get(p.name)
    if not st or st["started"] is None:
        log("start", p.name)
    elif st["paused_at"]:
        log("resume", p.name)
    m = meta(p)
    if not args.quiet:
        print((p / "problem.md").read_text(encoding="utf-8"))
        print(dim("-" * 72))
    rel = sol.relative_to(ROOT)
    print("Problem:      %s" % (p / "problem.md").relative_to(ROOT))
    print("Write here:   %s" % bold(str(rel)))
    print("Run tests:    python3 mlc.py test %s" % p.name[:2])
    if p.parent == TUTORIALS:
        print("Estimated lesson time: %d min" % m["minutes"])
    elif m["minutes"]:
        print("Target time:  %d min (the clock is running)" % m["minutes"])
    if args.open:
        open_in_editor([p / "problem.md", sol])


def cmd_next(args):
    st = load_state()
    for p in all_problems():
        if not st.get(p.name, {}).get("solved"):
            args.id = p.name
            return cmd_start(args)
    print(green("Everything is solved. Reset a problem to redo it, or ask Claude for new problems / a mock."))


def execute_tests(p, target, k=None, timeout=120, echo=True):
    """Run the tests of problem p against `target` in a child process.

    Returns (result dict, plain-text output, timed_out)."""
    cmd = [test_python(), "-u", str(Path(__file__).resolve()), "_run", p.name, str(target)]
    if k:
        cmd += ["-k", k]
    env = dict(os.environ, MLC_COLOR="1" if (USE_COLOR and echo) else "0", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            cwd=str(ROOT), universal_newlines=True, encoding="utf-8", errors="replace")
    timed_out = []

    def kill():
        timed_out.append(True)
        proc.kill()

    timer = threading.Timer(timeout, kill)
    timer.start()
    out, result = [], None
    try:
        for line in proc.stdout:
            if line.startswith(RESULT_MARK):
                result = json.loads(line[len(RESULT_MARK):])
                continue
            if echo:
                sys.stdout.write(line)
                sys.stdout.flush()
            out.append(line)
        proc.wait()
    finally:
        timer.cancel()
    if timed_out:
        msg = "Timed out after %ds -- an infinite loop, or an implementation that is far too slow.\n" % timeout
        if echo:
            print(red(msg))
        out.append(msg)
    if result is None:
        result = {"passed": 0, "total": 0, "failed": [], "todo": [], "tests": [],
                  "error": "timeout" if timed_out else "crash"}
    return result, ANSI_RE.sub("", "".join(out)), bool(timed_out)


def record_test(p, result, text, k=None):
    """Append a test run to the log and save its output. Returns (state before the run, elapsed_s, run_no)."""
    st = load_state().get(p.name) or fresh()
    elapsed = active_seconds(st, now())
    run_no = st["runs"] + (0 if k else 1)
    log("test", p.name, passed=result["passed"], total=result["total"], failed=result.get("failed", []),
        todo=result.get("todo", []), error=result.get("error"), elapsed_s=elapsed, partial=bool(k))
    LAST_RUN.mkdir(parents=True, exist_ok=True)
    (LAST_RUN / (p.name + ".txt")).write_text(text, encoding="utf-8")
    saved = dict(result, output=text, run_no=run_no, elapsed_s=elapsed, ts=now().isoformat(), partial=bool(k))
    (LAST_RUN / (p.name + ".json")).write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
    return st, elapsed, run_no


def cmd_test(args):
    p = resolve(args.id)
    target = reference_path(p) if args.ref else (p / "solution.py")
    if not target.exists():
        die("%s does not exist yet -- run first: python3 mlc.py start %s" % (target.relative_to(ROOT), p.name[:2]))
    result, text, _ = execute_tests(p, target, args.k, args.timeout, echo=True)
    if args.ref:
        return
    st, elapsed, run_no = record_test(p, result, text, args.k)

    m = meta(p)
    tail = []
    if not args.k:
        tail.append("run #%d" % run_no)
    if p.parent != TUTORIALS and elapsed is not None and not st["solved"]:
        t = "elapsed %s" % mmss(elapsed)
        if m["minutes"]:
            t += " / target %dm" % m["minutes"]
        tail.append(t)
    print(dim(" · ".join(tail)))
    all_pass = result["total"] and result["passed"] == result["total"] and not args.k
    if all_pass and not st["solved"]:
        print(green("All tests pass.") + " For interviewer-style feedback, tell Claude in the chat: review %s" % p.name[:2])
    q = count_questions(p)
    if q:
        print(dim("solution.py has %d `# Q:` question(s). Say `review %s` in the chat and Claude will answer each one." % (q, p.name[:2])))


def read_hints(p):
    f = p / "hints.md"
    if not f.exists():
        return []
    return [h.strip() for h in re.split(r"^---\s*$", f.read_text(encoding="utf-8"), flags=re.M) if h.strip()]


def do_reset(p):
    """Archive solution.py (if any), restore the stub, restart the clock. Returns the archive path or None."""
    sol = p / "solution.py"
    dst = None
    if sol.exists():
        arch = p / "attempts"
        arch.mkdir(exist_ok=True)
        dst = arch / (now().strftime("%Y%m%d-%H%M%S") + ".py")
        shutil.move(str(sol), str(dst))
    shutil.copyfile(str(p / "_stub.py"), str(sol))
    for ext in (".txt", ".json"):          # the previous attempt's test output no longer applies
        old = LAST_RUN / (p.name + ext)
        if old.exists():
            old.unlink()
    log("reset", p.name)
    log("start", p.name)
    return dst


def cmd_hint(args):
    p = resolve(args.id)
    hints = read_hints(p)
    if not hints:
        die("This problem has no canned hints. Ask Claude in the chat: hint %s" % p.name[:2])
    st = load_state().get(p.name) or fresh()
    n = len(hints) if args.all else min(st["hints"] + 1, len(hints))
    for i in range(n):
        print(bold("Hint %d/%d" % (i + 1, len(hints))))
        print(hints[i])
        print()
    if n > st["hints"]:
        log("hint", p.name, n=n)
    if n == len(hints):
        print(dim("No more canned hints. Still stuck? Say `hint %s` in the chat and Claude will look at your current code." % p.name[:2]))
    else:
        print(dim("Run the command again for the next hint."))


def cmd_ref(args):
    p = resolve(args.id)
    f = reference_path(p)
    if not f.exists():
        die("No reference solution: %s" % f)
    log("ref", p.name)
    print(f.read_text(encoding="utf-8"))
    print(dim("# reference solution: %s" % f.relative_to(ROOT)))


def cmd_reset(args):
    p = resolve(args.id)
    dst = do_reset(p)
    if dst:
        print("Previous attempt archived to %s" % dst.relative_to(ROOT))
    print("Reset %s; the clock has restarted." % p.name)


def cmd_doctor(args):
    info = env_info(refresh=True)
    print("python  %s  (%s)" % (info["python"], info["executable"]))
    if info["private_env"]:
        print(dim("        the private environment made by `python3 mlc.py setup`"))
    ok = True
    for lib in ("numpy", "torch"):
        if info[lib]:
            print(green("%-7s %s" % (lib, info[lib])))
        else:
            ok = False
            print(red("%-7s not installed" % lib))
    if ok:
        print(green("Environment looks good."))
    else:
        print(yellow("Install what is missing with:  python3 mlc.py setup"))
        print(dim("(a missing library only affects the problems that use it -- the `lib` column in the list)"))


def cmd_setup(args):
    ok = install_packages(print)
    if not ok:
        sys.exit(1)
    print(green("Ready. Tests will now run with %s" % venv_python()))


# --------------------------------------------------------------------------
# browser interface
# --------------------------------------------------------------------------

def problem_summary(p, st):
    m = meta(p)
    s = st.get(p.name) or dict(fresh(), solves=0, rounds=1)
    started = bool(s["started"]) or (p / "solution.py").exists()
    if s["solved"]:
        status = "solved"
    elif s["paused_at"]:
        status = "paused"
    elif s["last"]:
        status = "progress"
    elif started:
        status = "started"
    else:
        status = "new"
    return {
        "id": p.name, "num": p.name[:2], "title": m["title"], "lib": m["lib"], "minutes": m["minutes"],
        "level": m["level"], "skill": m.get("skill", ""), "status": status, "started": started, "solved": bool(s["solved"]),
        "first_try": bool(s["first_try"]), "runs": s["runs"], "solve_secs": s["solve_secs"],
        "hints_used": s["hints"], "peeked": s["peeked"], "solves": s["solves"],
        "last": list(s["last"]) if s["last"] else None,
        "paused": bool(s["paused_at"]),
        "elapsed_s": active_seconds(s, now()) if not s["solved"] else None,
    }


def problem_detail(p):
    d = problem_summary(p, load_state())
    sol = p / "solution.py"
    src = sol if sol.exists() else p / "_stub.py"
    hints = read_hints(p)
    d.update({
        "statement": (p / "problem.md").read_text(encoding="utf-8"),
        "code": src.read_text(encoding="utf-8"),
        "code_mtime": sol.stat().st_mtime if sol.exists() else None,
        "hints": hints[:d["hints_used"]], "hints_total": len(hints),
        "questions": "", "review": None, "review_mtime": None, "last_run": None, "reference": None,
        "path": str(sol.relative_to(ROOT)),
    })
    q = p / "questions.md"
    if q.exists():
        d["questions"] = q.read_text(encoding="utf-8")
    r = p / "review.md"
    if r.exists():
        d["review"] = r.read_text(encoding="utf-8")
        d["review_mtime"] = r.stat().st_mtime
    lr = LAST_RUN / (p.name + ".json")
    if lr.exists() and d["started"]:
        try:
            d["last_run"] = json.loads(lr.read_text(encoding="utf-8"))
        except ValueError:
            pass
    ref = reference_path(p)
    if d["peeked"] and ref.exists():
        d["reference"] = ref.read_text(encoding="utf-8")
    return d


def cmd_serve(args):
    import http.server
    import secrets
    import webbrowser
    from urllib.parse import urlparse

    ui = ROOT / "ui"
    if not (ui / "index.html").exists():
        die("ui/index.html is missing -- the browser interface files are not in this folder.")
    token = secrets.token_urlsafe(18)
    run_lock = threading.Lock()
    job = {"state": "idle", "log": []}      # the "Install numpy and torch" button
    types = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
             ".css": "text/css; charset=utf-8", ".txt": "text/plain; charset=utf-8"}

    def api(method, parts, body):
        """Returns (status, json-able). parts = path segments after /api/."""
        if method == "GET" and parts == ["state"]:
            st = load_state()
            return 200, {"problems": [problem_summary(p, st) for p in all_problems()],
                         "lessons": [problem_summary(p, st) for p in all_lessons("T")],
                         "numpy_lessons": [problem_summary(p, st) for p in all_lessons("N")],
                         "env": env_info(), "setup": {"state": job["state"], "log": job["log"][-12:]}}
        if parts == ["setup"]:
            if method == "POST" and job["state"] != "running":
                job["state"], job["log"] = "running", []

                def work():
                    try:
                        ok = install_packages(job["log"].append)
                    except Exception as e:
                        job["log"].append("%s: %s" % (type(e).__name__, e))
                        ok = False
                    job["state"] = "done" if ok else "failed"

                threading.Thread(target=work, daemon=True).start()
            return 200, {"state": job["state"], "log": job["log"][-12:], "env": env_info()}
        if len(parts) >= 2 and parts[0] == "problem":
            hits = [p for p in all_problems() + all_lessons() if p.name == parts[1]]
            if not hits:
                return 404, {"error": "unknown problem"}
            p = hits[0]
            action = parts[2] if len(parts) > 2 else None
            sol = p / "solution.py"
            if method == "GET" and action is None:
                return 200, problem_detail(p)
            if method != "POST":
                return 405, {"error": "method not allowed"}
            if action in ("pause", "resume"):
                if not run_lock.acquire(False):
                    return 409, {"error": "Wait for the current test run to finish."}
                try:
                    state = load_state().get(p.name) or fresh()
                    if not state["started"] and not state["solved"] and sol.exists():
                        log("start", p.name)
                        state = load_state()[p.name]
                    if state["solved"] or not state["started"]:
                        return 409, {"error": "Only an active attempt can be paused or resumed."}
                    if bool(state["paused_at"]) != (action == "pause"):
                        log(action, p.name)
                    return 200, problem_detail(p)
                finally:
                    run_lock.release()
            if action == "start":
                if not sol.exists():
                    shutil.copyfile(str(p / "_stub.py"), str(sol))
                st = load_state().get(p.name)
                if not st or st["started"] is None:
                    log("start", p.name)
                return 200, problem_detail(p)
            if action == "save":
                sol.write_text(body.get("code", ""), encoding="utf-8")
                return 200, {"code_mtime": sol.stat().st_mtime}
            if action == "test":
                if not run_lock.acquire(False):
                    return 409, {"error": "a test run is already in progress"}
                try:
                    if (load_state().get(p.name) or fresh())["paused_at"]:
                        return 409, {"error": "Resume the attempt before running tests."}
                    if "code" in body:
                        sol.write_text(body["code"], encoding="utf-8")
                    if not sol.exists():
                        return 409, {"error": "start the problem first"}
                    result, text, timed_out = execute_tests(p, sol, None, int(body.get("timeout", 120)), echo=False)
                    st, elapsed, run_no = record_test(p, result, text)
                finally:
                    run_lock.release()
                all_pass = bool(result["total"]) and result["passed"] == result["total"]
                return 200, {"run": dict(result, output=text, run_no=run_no, elapsed_s=elapsed, timed_out=timed_out),
                             "solved_now": all_pass and not st["solved"], "detail": problem_detail(p)}
            if action == "hint":
                hints = read_hints(p)
                st = load_state().get(p.name) or fresh()
                n = min(st["hints"] + 1, len(hints))
                if n > st["hints"]:
                    log("hint", p.name, n=n)
                return 200, problem_detail(p)
            if action == "ref":
                log("ref", p.name)
                return 200, problem_detail(p)
            if action == "reset":
                do_reset(p)
                return 200, problem_detail(p)
            if action == "questions":
                (p / "questions.md").write_text(body.get("text", ""), encoding="utf-8")
                return 200, {"ok": True}
        return 404, {"error": "not found"}

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def reply(self, code, body, ctype="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def handle_any(self, method):
            # Only this machine's browser, only the page this server handed out:
            # the Host check stops DNS rebinding, the token stops other web pages from calling the API.
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in ("127.0.0.1", "localhost"):
                return self.reply(403, {"error": "forbidden"})
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if path.startswith("/api/"):
                if not secrets.compare_digest(self.headers.get("X-MLC-Token") or "", token):
                    return self.reply(403, {"error": "bad token -- reload the page"})
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    code, obj = api(method, [x for x in path[5:].split("/") if x], body)
                except Exception as e:
                    traceback.print_exc()
                    code, obj = 500, {"error": "%s: %s" % (type(e).__name__, e)}
                return self.reply(code, obj)
            if method != "GET":
                return self.reply(405, {"error": "method not allowed"})
            if path == "/favicon.ico":
                return self.reply(204, b"", "image/x-icon")
            if path in ("/", "/index.html"):
                html = (ui / "index.html").read_text(encoding="utf-8").replace("__MLC_TOKEN__", token)
                return self.reply(200, html.encode("utf-8"), types[".html"])
            f = (ui / path.lstrip("/")).resolve()
            if ui.resolve() in f.parents and f.is_file() and f.suffix in types:
                return self.reply(200, f.read_bytes(), types[f.suffix])
            return self.reply(404, {"error": "not found"})

        def do_GET(self):
            self.handle_any("GET")

        def do_POST(self):
            self.handle_any("POST")

    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        die("No free port between %d and %d." % (args.port, args.port + 19))
    url = "http://127.0.0.1:%d/" % port
    print("ML coding practice is running at %s" % bold(url))
    print(dim("Tests run with this Python: %s" % test_python()))
    print(dim("Leave this terminal open. Stop with Ctrl+C."))
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


# --------------------------------------------------------------------------
# test child process
# --------------------------------------------------------------------------

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def short_tb(exc, target):
    """Traceback limited to frames in the user's file (falls back to everything outside mlc.py)."""
    frames = traceback.extract_tb(exc.__traceback__)
    mine = [f for f in frames if os.path.abspath(f.filename) == os.path.abspath(str(target))]
    if not mine:
        mine = [f for f in frames if os.path.abspath(f.filename) != os.path.abspath(__file__)]
    lines = []
    for f in mine:
        lines.append("%s:%d in %s" % (os.path.basename(f.filename), f.lineno, f.name))
        if f.line:
            lines.append("    " + f.line)
    last = traceback.format_exception_only(type(exc), exc)
    lines.extend(l.rstrip("\n") for l in "".join(last).splitlines())
    return lines


def indent(lines, limit=24):
    if len(lines) > limit:
        lines = lines[:limit] + ["... (%d more lines)" % (len(lines) - limit)]
    return "\n".join("        " + l for l in lines)


def emit(passed, total, failed, todo, error=None, tests=None, error_text=None):
    print(RESULT_MARK + json.dumps({"passed": passed, "total": total, "failed": failed, "todo": todo, "error": error,
                                    "tests": tests or [], "error_text": error_text}))


def cmd_run(args):
    pdir = resolve(args.name)
    target = Path(args.target)
    sys.path.insert(0, str(PROBLEMS))
    m = meta(pdir)
    print(bold("%s  %s" % (args.name[:2], m["title"])))
    try:
        tests_mod = load_module("mlc_tests", pdir / "tests.py")
    except ImportError as e:
        print(red("  Cannot import a test dependency: %s" % e))
        hint = "This problem needs %s. Install it with:  python3 mlc.py setup  (or the install button in the browser interface)" % m["lib"]
        print("  " + hint)
        return emit(0, 0, [], [], "missing_dependency", error_text="Cannot import a test dependency: %s\n%s" % (e, hint))
    tests = [(n, f) for n, f in vars(tests_mod).items() if n.startswith("test_") and callable(f)]
    if args.k:
        tests = [(n, f) for n, f in tests if args.k in n]
    try:
        sol = load_module("solution", target)
    except BaseException as e:  # SyntaxError, ImportError, top-level crash
        print(red("  solution.py failed to import:"))
        lines = (short_tb(e, target) if not isinstance(e, SyntaxError)
                 else [l.rstrip("\n") for l in traceback.format_exception_only(type(e), e)])
        print(indent(lines))
        return emit(0, len(tests), [n for n, _ in tests], [], "import_error", error_text="\n".join(lines))

    passed, failed, todo, details = 0, [], [], []
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn(sol)
        except NotImplementedError:
            todo.append(name)
            details.append({"name": name, "status": "todo", "msg": "", "ms": 0})
            print("  %s %s  %s" % (dim("…"), name, dim("not implemented")))
            continue
        except AssertionError as e:
            failed.append(name)
            print("  %s %s" % (red("✗"), name))
            msg = str(e).strip().splitlines() or short_tb(e, target)
            details.append({"name": name, "status": "fail", "msg": "\n".join(msg[:24]), "ms": 0})
            print(indent(msg))
            continue
        except Exception as e:
            failed.append(name)
            print("  %s %s  %s" % (red("✗"), name, red("(error)")))
            tb = short_tb(e, target)
            details.append({"name": name, "status": "error", "msg": "\n".join(tb[:24]), "ms": 0})
            print(indent(tb))
            continue
        passed += 1
        ms = (time.perf_counter() - t0) * 1000
        details.append({"name": name, "status": "pass", "msg": "", "ms": int(ms)})
        print("  %s %s%s" % (green("✓"), name, dim("  %.0fms" % ms) if ms >= 50 else ""))
    total = len(tests)
    summary = "%d/%d passed" % (passed, total)
    if todo:
        summary += ", %d not implemented" % len(todo)
    print((green if passed == total and total else yellow)(summary))
    emit(passed, total, failed, todo, tests=details)


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(prog="mlc.py", description="ML coding practice runner",
                                 epilog="Run without arguments to list all problems.")
    sub = ap.add_subparsers(dest="cmd", metavar="{serve,setup,list,tutorial,start,next,test,hint,ref,reset,doctor}")
    sp = sub.add_parser("serve", help="open the browser interface")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    tutorial = sub.add_parser("tutorial", help="list the PyTorch or NumPy preparation lessons")
    tutorial.add_argument("track", nargs="?", default="pytorch", choices=("pytorch", "numpy"))
    sub.add_parser("list", help="list problems and progress")
    sp = sub.add_parser("start", help="start a problem")
    sp.add_argument("id")
    sp.add_argument("-o", "--open", action="store_true", help="open in your editor (MLC_EDITOR / cursor / code)")
    sp.add_argument("-q", "--quiet", action="store_true", help="do not print the problem statement")
    sp = sub.add_parser("next", help="start the first unsolved problem")
    sp.add_argument("-o", "--open", action="store_true")
    sp.add_argument("-q", "--quiet", action="store_true")
    sp = sub.add_parser("test", help="run the tests")
    sp.add_argument("id")
    sp.add_argument("-k", default=None, help="only run tests whose name contains this string")
    sp.add_argument("--ref", action="store_true", help="run the tests against the reference solution (not logged)")
    sp.add_argument("--timeout", type=int, default=120)
    sp = sub.add_parser("hint", help="reveal the next hint")
    sp.add_argument("id")
    sp.add_argument("--all", action="store_true")
    sp = sub.add_parser("ref", help="print the reference solution")
    sp.add_argument("id")
    sp = sub.add_parser("reset", help="archive your attempt and restart from the empty stub")
    sp.add_argument("id")
    sub.add_parser("doctor", help="check the Python environment")
    sub.add_parser("setup", help="install numpy and torch into a private environment")
    sp = sub.add_parser("_run")
    sp.add_argument("name")
    sp.add_argument("target")
    sp.add_argument("-k", default=None)
    args = ap.parse_args()
    {
        None: cmd_list, "list": cmd_list, "tutorial": cmd_tutorial, "start": cmd_start, "next": cmd_next, "test": cmd_test,
        "hint": cmd_hint, "ref": cmd_ref, "reset": cmd_reset, "doctor": cmd_doctor, "serve": cmd_serve, "setup": cmd_setup,
        "_run": cmd_run,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
