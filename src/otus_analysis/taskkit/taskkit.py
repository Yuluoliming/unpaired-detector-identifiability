# -*- coding: utf-8 -*-
"""otus_analysis.taskkit.taskkit -- shared plumbing for otus_program task scripts.

A task script imports this module instead of re-typing these functions.
Standard library only; numpy objects are handled by plain() when numpy is loaded.

Command line (always with -B):
    python -B taskkit.py sha256 <file> [<file> ...]
    python -B taskkit.py add-fix <FIXES.json> <what> <before.txt> <after.txt>
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
import traceback

KIT_VERSION = "1.0.0"

# Names a task script must import from here and must not define itself (checked by lint.py).
PLUMBING_NAMES = (
    "sha256_file", "load_json", "read_json", "write_json", "plain", "sanitize", "clean",
    "env_versions", "env_info", "load_frozen", "load_mod", "load_module",
    "Tee", "start_log", "status_append", "append_status",
    "freeze_check", "check_frozen", "read_fixes", "cell", "out_files",
)


def sha256_file(path):
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plain(obj):
    """Builtin types only: numpy arrays and scalars converted, non-finite floats become None."""
    np = sys.modules.get("numpy")
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if np is not None:
        if isinstance(obj, np.ndarray):
            return plain(obj.tolist())
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path, obj):
    """Write obj as UTF-8 JSON (no NaN, numpy converted); returns the sha256 of the file."""
    text = json.dumps(plain(obj), ensure_ascii=False, indent=1, allow_nan=False)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.write("\n")
    os.replace(tmp, path)
    return sha256_file(path)


def need(obj, *keys):
    """obj[k1][k2]...; a missing level raises KeyError that names the full path."""
    cur = obj
    for i, k in enumerate(keys):
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            raise KeyError("missing {} (failed at level {}: {!r})".format(
                "/".join(str(x) for x in keys), i + 1, k))
    return cur


def get(obj, *keys, default=None):
    """Like need(), but a missing level returns default."""
    try:
        return need(obj, *keys)
    except KeyError:
        return default


def env_versions(modules=("numpy", "scipy", "torch")):
    """Versions of python, this kit and the listed modules (None when a module is not installed)."""
    out = {"python": platform.python_version(), "platform": platform.platform(), "kit": KIT_VERSION}
    for name in modules:
        try:
            out[name] = str(importlib.import_module(name).__version__)
        except Exception:
            out[name] = None
    return out


def load_frozen(name, path, sha256):
    """Import a frozen script as a module after its sha256 has been checked."""
    got = sha256_file(path)
    if got != sha256:
        raise RuntimeError("sha256 mismatch: {} is {} but {} is expected".format(path, got, sha256))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_inputs(table):
    """table: rows (tag, path, expected sha256).  Returns {"inputs": {tag: row}, "pass": bool}."""
    rows, ok = {}, True
    for tag, path, want in table:
        exists = os.path.isfile(path)
        got = sha256_file(path) if exists else None
        good = bool(exists and got == want)
        rows[tag] = {"path": path, "exists": bool(exists), "sha256": got, "expected": want,
                     "bytes": int(os.path.getsize(path)) if exists else None, "pass": good}
        ok = ok and good
    return {"inputs": rows, "pass": bool(ok)}


def cell(present, value, spec=None, word=None):
    """One field of a closing block: "未完成" when the step is absent, "-" when the value is None."""
    if not present:
        return "未完成"
    if value is None:
        return "-"
    if word is not None:
        return word(value)
    if spec is None:
        return str(value)
    return spec.format(value)


def yes_no(value):
    return "是" if value else "否"


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Tee(object):
    """Writes to the console and to the log file; a console failure never stops the step."""

    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, text):
        try:
            self.console.write(text)
        except Exception:
            pass
        self.log.write(text)
        return len(text)

    def flush(self):
        try:
            self.console.flush()
        except Exception:
            pass
        self.log.flush()

    def isatty(self):
        return False


class Task(object):
    """Files of one task under its output directory.

    frozen_files: the scripts of the task, driver first.  Their sha256 are recorded by S1
    (key "frozen" of the S1 JSON) and compared by freeze_check() in later steps.
    """

    def __init__(self, name, out_dir, frozen_files):
        self.name = name
        self.out = os.path.abspath(out_dir)
        self.logs = os.path.join(self.out, "logs")
        self.status_path = os.path.join(self.out, name + "_STATUS.md")
        self.fixes_path = os.path.join(self.out, "FIXES.json")
        self.block_path = os.path.join(self.out, name + "_CLOSING_BLOCK.txt")
        self.frozen_files = [os.path.abspath(p) for p in frozen_files]

    def path(self, *parts):
        return os.path.join(self.out, *parts)

    def status(self, text):
        """Append one entry to the status file (created with its header when absent)."""
        os.makedirs(self.out, exist_ok=True)
        if not os.path.exists(self.status_path):
            with open(self.status_path, "w", encoding="utf-8", newline="\n") as f:
                f.write("# {} 状态文件（只在文末追加）\n\n".format(self.name))
        with open(self.status_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")

    def hashes(self):
        return {os.path.basename(p): sha256_file(p) for p in self.frozen_files}

    def script_sha256(self):
        return sha256_file(self.frozen_files[0])

    def freeze_check(self, s1_path, require_pass=True):
        """The scripts are the ones S1 recorded, and S1 passed."""
        s1 = load_json(s1_path)
        want, got = s1.get("frozen"), self.hashes()
        if want != got:
            raise RuntimeError("freeze mismatch: scripts are {} but S1 recorded {}".format(got, want))
        if require_pass and not s1.get("all_pass"):
            raise RuntimeError("all_pass is not true in " + s1_path)
        return got

    def fixes(self):
        """{"n": count, "items": list}.  FIXES.json is a JSON list; the count is its length."""
        if not os.path.exists(self.fixes_path):
            return {"n": 0, "items": []}
        items = load_json(self.fixes_path)
        if not isinstance(items, list):
            raise ValueError("FIXES.json must be a JSON list: " + self.fixes_path)
        return {"n": len(items), "items": items}

    def add_fix(self, what, before, after):
        items = self.fixes()["items"]
        items.append({"n": len(items) + 1, "time": now(), "what": what, "before": before, "after": after})
        write_json(self.fixes_path, items)
        return len(items)

    def steps_done(self, paths):
        """Number of the given step outputs that exist."""
        return sum(1 for p in paths if os.path.exists(p))

    def out_files(self, exclude=()):
        """Names of the files directly under the output directory, sorted."""
        names = []
        for entry in sorted(os.listdir(self.out)):
            if os.path.isfile(os.path.join(self.out, entry)) and entry not in exclude:
                names.append(entry)
        return names

    def write_block(self, lines):
        """Write the closing block (one string per line); returns its text."""
        for line in lines:
            if not isinstance(line, str) or "\n" in line:
                raise ValueError("closing block line is not a single-line string: {!r}".format(line))
        text = "\n".join(lines) + "\n"
        with open(self.block_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return text


def utf8_stdio():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def run_steps(task, steps, expect, setup=None, argv=None):
    """Run one step chosen by --step.  Returns the exit code (0 or 1); call sys.exit() on it.

    steps:  {name: function without arguments returning {"summary": str, "json": path or None}}
    expect: {name: the expectation written to the status file before the step runs}
    setup:  optional function without arguments, called before the step (imports, frozen modules).
    The step's output goes to the console and to <out>/logs/<step>.log (UTF-8).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=list(steps.keys()))
    step = ap.parse_args(argv).step
    os.makedirs(task.logs, exist_ok=True)
    utf8_stdio()
    log = open(os.path.join(task.logs, step + ".log"), "w", encoding="utf-8", newline="\n")
    console = (sys.stdout, sys.stderr)
    sys.stdout, sys.stderr = Tee(console[0], log), Tee(console[1], log)
    code = 0
    try:
        task.status("### {} {}".format(step, now()))
        task.status("预期：{}".format(expect[step]))
        if setup is not None:
            setup()
        res = steps[step]()
        if not isinstance(res, dict) or not isinstance(res.get("summary"), str):
            raise TypeError("step {} must return a dict with a string under 'summary'".format(step))
        task.status("实际：{}".format(res["summary"]))
        sha = "-"
        if res.get("json"):
            sha = sha256_file(res["json"])
            task.status("{} sha256 = {}".format(os.path.basename(res["json"]), sha))
        print("STEP_OK {} {}".format(step, sha))
    except Exception as exc:
        traceback.print_exc()
        task.status("实际：失败 {}: {}".format(type(exc).__name__, exc))
        print("STEP_FAIL {}".format(step))
        code = 1
    finally:
        # restore the console before the log is closed (otherwise the interpreter exits with 120)
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = console
        log.close()
    return code


def _cli(argv):
    utf8_stdio()
    if len(argv) >= 2 and argv[0] == "sha256":
        for p in argv[1:]:
            print("{}  {}".format(sha256_file(p), p))
        return 0
    if len(argv) == 5 and argv[0] == "add-fix":
        fixes_path, what, before_path, after_path = argv[1:]
        with open(before_path, "r", encoding="utf-8") as f:
            before = f.read()
        with open(after_path, "r", encoding="utf-8") as f:
            after = f.read()
        task = Task("FIX", os.path.dirname(os.path.abspath(fixes_path)), [])
        task.fixes_path = os.path.abspath(fixes_path)
        print("fixes recorded: {}".format(task.add_fix(what, before, after)))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
