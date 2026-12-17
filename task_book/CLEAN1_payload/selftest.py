# -*- coding: utf-8 -*-
"""otus_analysis.taskkit.selftest -- known answers for taskkit and lint.

    python -B selftest.py            (work files go to a temporary directory)
Exit code 0: every test passed.  The result is printed as JSON.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lint as L       # noqa: E402
import taskkit as T    # noqa: E402

GOOD_DRIVER = '''# -*- coding: utf-8 -*-
"""demo driver"""
import os
import sys

sys.path.insert(0, os.environ["OTUS_TASKLIB_DIR"])
import taskkit as T

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_out")
TASK = T.Task("DEMO", OUT, [os.path.abspath(__file__)])


def run_a():
    p = TASK.path("A.json")
    T.write_json(p, {"x": 1.5, "文字": "通过", "frozen": TASK.hashes(), "all_pass": True})
    print("步骤 A 完成")
    return {"json": p, "summary": "x=1.5"}


def run_b():
    TASK.freeze_check(TASK.path("A.json"))
    raise RuntimeError("坏了")


def run_c():
    return ("not", "a dict")


if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, {"A": run_a, "B": run_b, "C": run_c},
                         {"A": "x=1.5", "B": "失败", "C": "失败"}))
'''

BAD_DRIVER = '''import argparse
import importlib.util
P_A = "C:\\\\data\\\\a"
P_B = "D:/data/b"


def sha256_file(path):
    return "%s" % path


def run():
    spec = importlib.util.spec_from_file_location("m", P_A)
    G = importlib.util.module_from_spec(spec)
    G.OUT = P_B
    try:
        pass
    except:
        pass
'''

BAD_CORE = '''import sys
N = 3
COUNT = 0


def f(x):
    global COUNT
    COUNT += 1
    print(x)
    return "%d" % x


sys.path.insert(0, ".")
'''

SOURCE = '''import math
K = (1, 2, 3)
OTHER = 5


def f(x):
    """doc"""
    return math.sqrt(x) + K[0]


def g(x):
    return x + 1


def main():
    print(f(4.0))
'''


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    return path


def _rules(res):
    return sorted(set(e["rule"] for e in res["errors"]))


def _raises(kind, fn, *args):
    try:
        fn(*args)
    except kind:
        return True
    except Exception:
        return False
    return False


def kit_tests(work):
    t = {}
    p = _write(os.path.join(work, "abc.txt"), "abc")
    t["sha256_known"] = T.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    obj = {"a": float("nan"), "b": [float("inf"), 1.25], "c": (1, 2), 3: "文字", "d": True}
    np = None
    try:
        import numpy as np
    except Exception:
        pass
    if np is not None:
        obj["e"] = np.arange(3, dtype=np.int64)
        obj["f"] = np.float32(0.5)
        obj["g"] = np.bool_(True)
        obj["h"] = np.array([np.nan, 2.0])
    pj = os.path.join(work, "o.json")
    sha = T.write_json(pj, obj)
    back = T.load_json(pj)
    want = {"a": None, "b": [None, 1.25], "c": [1, 2], "3": "文字", "d": True}
    if np is not None:
        want.update({"e": [0, 1, 2], "f": 0.5, "g": True, "h": [None, 2.0]})
    t["json_roundtrip"] = back == want
    t["json_sha_returned"] = sha == T.sha256_file(pj)
    with open(pj, "rb") as f:
        raw = f.read()
    t["json_utf8_no_nan_lf"] = ("文字".encode("utf-8") in raw) and (b"NaN" not in raw) and (b"\r" not in raw)
    t["json_no_tmp_left"] = not os.path.exists(pj + ".tmp")
    t["need_get"] = (T.need({"a": {"b": [5, 6]}}, "a", "b", 1) == 6 and T.get({"a": 1}, "a", "b", default=7) == 7
                     and _raises(KeyError, T.need, {"a": {}}, "a", "b"))
    chk = T.check_inputs([("ok", p, T.sha256_file(p)), ("bad", p, "0" * 64),
                          ("gone", os.path.join(work, "none.txt"), "0" * 64)])
    t["check_inputs"] = (chk["pass"] is False and chk["inputs"]["ok"]["pass"] is True
                         and chk["inputs"]["bad"]["pass"] is False and chk["inputs"]["gone"]["exists"] is False
                         and chk["inputs"]["ok"]["bytes"] == 3)
    pm = _write(os.path.join(work, "frozen_mod.py"), "VALUE = 41\n\ndef inc(x):\n    return x + 1\n")
    mod = T.load_frozen("selftest_frozen_mod", pm, T.sha256_file(pm))
    t["load_frozen"] = mod.inc(mod.VALUE) == 42
    t["load_frozen_mismatch"] = _raises(RuntimeError, T.load_frozen, "x_mod", pm, "0" * 64)
    out = os.path.join(work, "task_out")
    task = T.Task("DEMO", out, [pm])
    task.status("第一行")
    task.status("second")
    with open(task.status_path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    t["status_append"] = lines[0].startswith("# DEMO") and lines[-3:] == ["第一行", "second", ""]
    t["fixes_empty"] = task.fixes() == {"n": 0, "items": []}
    task.add_fix("改了一处", "a = 1", "a = 2")
    task.add_fix("又一处", "b", "c")
    fx = task.fixes()
    t["fixes_count"] = fx["n"] == 2 and fx["items"][1]["n"] == 2 and fx["items"][0]["before"] == "a = 1"
    _write(task.fixes_path, '{"n_changes": 1}')
    t["fixes_not_list"] = _raises(ValueError, task.fixes)
    s1 = task.path("S1.json")
    T.write_json(s1, {"frozen": task.hashes(), "all_pass": True})
    t["freeze_ok"] = task.freeze_check(s1) == task.hashes()
    T.write_json(s1, {"frozen": task.hashes(), "all_pass": False})
    t["freeze_not_passed"] = _raises(RuntimeError, task.freeze_check, s1)
    T.write_json(s1, {"frozen": {"frozen_mod.py": "0" * 64}, "all_pass": True})
    t["freeze_mismatch"] = _raises(RuntimeError, task.freeze_check, s1)
    text = task.write_block(["完成 1/1", "比例 50%"])
    with open(task.block_path, "rb") as f:
        t["block_written"] = f.read() == text.encode("utf-8") and text.count("\n") == 2
    t["block_rejects_multiline"] = _raises(ValueError, task.write_block, ["a\nb"])
    t["cell"] = ([T.cell(False, 1), T.cell(True, None), T.cell(True, 0.5, "{:.2f}"),
                  T.cell(True, True, word=T.yes_no)] == ["未完成", "-", "0.50", "是"])
    t["out_files"] = task.out_files(exclude=("FIXES.json",)) == ["DEMO_CLOSING_BLOCK.txt", "DEMO_STATUS.md", "S1.json"]
    t["steps_done"] = task.steps_done([s1, task.path("none.json")]) == 1
    env = T.env_versions(("json", "no_such_module_xyz"))
    t["env_versions"] = env["kit"] == T.KIT_VERSION and env["no_such_module_xyz"] is None and bool(env["python"])
    return t


def driver_tests(work):
    """A real driver run in a child process: exit codes, log, status file."""
    t = {}
    out = os.path.join(work, "demo_out")
    drv = _write(os.path.join(work, "demo_driver.py"), GOOD_DRIVER)
    env = dict(os.environ)
    env["OTUS_TASKLIB_DIR"] = HERE
    codes = {}
    for step in ("A", "B", "C"):
        r = subprocess.run([sys.executable, "-B", drv, "--step", step], stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, env=env)
        codes[step] = r.returncode
    t["exit_codes"] = codes == {"A": 0, "B": 1, "C": 1}
    try:
        with open(os.path.join(out, "logs", "A.log"), "r", encoding="utf-8") as f:
            log_a = f.read()
        with open(os.path.join(out, "logs", "B.log"), "r", encoding="utf-8") as f:
            log_b = f.read()
        with open(os.path.join(out, "DEMO_STATUS.md"), "r", encoding="utf-8") as f:
            status = f.read()
        a = T.load_json(os.path.join(out, "A.json"))
        t["log_utf8"] = "步骤 A 完成" in log_a and "STEP_OK A " in log_a
        t["log_traceback"] = "RuntimeError: 坏了" in log_b and "STEP_FAIL B" in log_b
        t["status_lines"] = (status.count("预期：") == 3 and "实际：x=1.5" in status
                             and "A.json sha256 = " + T.sha256_file(os.path.join(out, "A.json")) in status
                             and "实际：失败 RuntimeError: 坏了" in status and "实际：失败 TypeError" in status)
        t["frozen_recorded"] = a["frozen"] == {"demo_driver.py": T.sha256_file(drv)}
    except Exception:
        t["driver_outputs_readable"] = False
    t["driver_lint_clean"] = L.lint_file(drv, "driver")["errors"] == []
    return t


def lint_tests(work):
    t = {}
    bad = L.lint_file(_write(os.path.join(work, "bad_driver.py"), BAD_DRIVER), "driver")
    t["lint_bad_driver"] = _rules(bad) == ["ARGPARSE", "BARE_EXCEPT", "IMPORTLIB", "PATCH", "PATH", "PERCENT",
                                           "PLUMBING", "RUN_STEPS"]
    core = L.lint_file(_write(os.path.join(work, "bad_core.py"), BAD_CORE), "core")
    t["lint_bad_core"] = _rules(core) == ["GLOBAL", "PRINT", "SYS", "TOPLEVEL"]
    long_src = "def f():\n" + "".join("    x{} = {}\n".format(i, i) for i in range(L.MAX_FUNCTION_LINES)) + "    return 0\n"
    lw = L.lint_file(_write(os.path.join(work, "long_core.py"), long_src), "core")
    t["lint_long_function"] = lw["errors"] == [] and [w["rule"] for w in lw["warnings"]] == ["LONG_FUNCTION"]
    t["lint_parse_error"] = _rules(L.lint_file(_write(os.path.join(work, "broken.py"), "def f(:\n"), "core")) == ["PARSE"]
    src = _write(os.path.join(work, "source.py"), SOURCE)
    same = _write(os.path.join(work, "core_same.py"),
                  'import math\nK = (1, 2, 3)\n\n\ndef f(x):\n    """doc"""\n    return math.sqrt(x) + K[0]\n')
    t["verbatim_same"] = L.verbatim(same, src, required=("f", "K"))["errors"] == []
    diff = _write(os.path.join(work, "core_diff.py"),
                  'import math\nK = (1, 2, 4)\n\n\ndef f(x):\n    """doc"""\n    return math.sqrt(x) + K[1]\n\n\ndef h(x):\n    return x\n')
    v = L.verbatim(diff, src, required=("f", "g"))
    t["verbatim_diff"] = sorted((e["rule"], e["msg"]) for e in v["errors"]) == [
        ("DIFFERS", "constant K"), ("DIFFERS", "function f"), ("MISSING", "g"), ("NOT_IN_SOURCE", "function h")]
    return t


def run(work=None):
    """Run every test; work: a directory under which this run makes its own new directory."""
    if work is None:
        work = tempfile.mkdtemp(prefix="taskkit_selftest_")
    # a fresh directory for every run: the tests start from an empty state
    work = os.path.join(work, "run_{}_{}".format(time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
    n = 0
    while os.path.exists(work + "_{}".format(n)):
        n += 1
    work = work + "_{}".format(n)
    os.makedirs(work)
    tests = {}
    for group in (kit_tests, lint_tests, driver_tests):
        try:
            tests.update(group(work))
        except Exception as exc:
            tests[group.__name__ + "_crashed"] = False
            tests[group.__name__ + "_error"] = "{}: {}".format(type(exc).__name__, exc)
    flags = [v for v in tests.values() if isinstance(v, bool)]
    return {"tests": tests, "n": len(flags), "n_pass": sum(1 for v in flags if v),
            "pass": bool(flags and all(flags)), "kit": T.KIT_VERSION, "work": work}


if __name__ == "__main__":
    T.utf8_stdio()
    result = run()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    sys.exit(0 if result["pass"] else 1)
