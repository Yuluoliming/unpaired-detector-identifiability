# -*- coding: utf-8 -*-
"""otus_analysis.taskkit.lint -- structural checks for task scripts written on top of taskkit.

A task has one driver (steps, paths, criteria read-out) and zero or more core modules
(functions and constants only; no side effects).

Command line (always with -B):
    python -B lint.py driver <file>
    python -B lint.py core <file> [<frozen source the functions were moved from>]
Exit code 0: no errors.  1: errors.  The result is printed as JSON.
A percent sign that formats a string is an error in a driver only (a core module moved
verbatim from a frozen script is left as it is).
"""
import ast
import json
import os
import re
import sys

PLUMBING_NAMES = (
    "sha256_file", "load_json", "read_json", "write_json", "plain", "sanitize", "clean",
    "env_versions", "env_info", "load_frozen", "load_mod", "load_module",
    "Tee", "start_log", "status_append", "append_status",
    "freeze_check", "check_frozen", "read_fixes", "cell", "out_files",
)
MAX_FUNCTION_LINES = 80
ABS_PATH = re.compile(r"[A-Za-z]:[\\/]")


def _err(errors, rule, node, msg):
    errors.append({"rule": rule, "line": int(getattr(node, "lineno", 0)), "msg": msg})


def _call_name(node):
    f = node.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return ""


def _frozen_names(tree):
    """Names bound to a module loaded from a file (load_frozen or importlib by hand)."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if _call_name(node.value) in ("load_frozen", "module_from_spec", "load_mod", "load_module"):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
    return names


def lint_file(path, role):
    """role: "driver" or "core".  Returns {"file", "role", "errors", "warnings", "metrics"}.
    Errors are rule violations; warnings (functions longer than the limit) are reported apart."""
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    errors, warnings = [], []
    out = {"file": os.path.basename(path), "role": role, "errors": errors, "warnings": warnings, "metrics": {}}
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        errors.append({"rule": "PARSE", "line": int(exc.lineno or 0), "msg": str(exc.msg)})
        return out
    frozen = _frozen_names(tree)
    n_abs, n_run_steps = 0, 0
    funcs = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append((node.name, node.end_lineno - node.lineno + 1))
        if isinstance(node, ast.Attribute) and node.attr in ("spec_from_file_location", "module_from_spec"):
            _err(errors, "IMPORTLIB", node, "load frozen scripts with taskkit.load_frozen")
        if role == "driver" and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            left = node.left
            if isinstance(left, ast.JoinedStr) or (isinstance(left, ast.Constant) and isinstance(left.value, str)):
                _err(errors, "PERCENT", node, "string formatted with %; use str.format or an f-string")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and ABS_PATH.search(node.value):
            n_abs += 1
            if role == "core" or n_abs > 1:
                _err(errors, "PATH", node, "absolute path literal; build paths from the single ROOT constant")
        if isinstance(node, (ast.Assign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id in frozen:
                    _err(errors, "PATCH", node, "assigns to {}.{}: a loaded module must not be modified".format(
                        t.value.id, t.attr))
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            _err(errors, "BARE_EXCEPT", node, "bare except")
        if isinstance(node, ast.Call) and _call_name(node) == "run_steps":
            n_run_steps += 1
        if role == "core":
            if isinstance(node, ast.Global):
                _err(errors, "GLOBAL", node, "global statement in a core module")
            if isinstance(node, ast.Call) and _call_name(node) == "print":
                _err(errors, "PRINT", node, "print in a core module; return values instead")
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "sys"
                    and node.attr in ("path", "stdout", "stderr", "argv")):
                _err(errors, "SYS", node, "sys.{} used in a core module".format(node.attr))
    n_top = 0
    for i, node in enumerate(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in PLUMBING_NAMES:
            _err(errors, "PLUMBING", node, "{} is defined here; import it from taskkit".format(node.name))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                if role == "driver" and a.name == "argparse":
                    _err(errors, "ARGPARSE", node, "argparse in a driver; taskkit.run_steps parses --step")
            continue
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        if i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        n_top += 1
        if role == "core" and not isinstance(node, (ast.Assign, ast.AnnAssign)):
            _err(errors, "TOPLEVEL", node, "a core module holds imports, constants, functions and classes only")
    if role == "driver" and n_run_steps == 0:
        errors.append({"rule": "RUN_STEPS", "line": 0, "msg": "a driver ends with sys.exit(taskkit.run_steps(...))"})
    for name, n in funcs:
        if n > MAX_FUNCTION_LINES:
            warnings.append({"rule": "LONG_FUNCTION", "line": 0,
                             "msg": "{} has {} lines (limit {})".format(name, n, MAX_FUNCTION_LINES)})
    longest = max(funcs, key=lambda x: x[1]) if funcs else ("", 0)
    out["metrics"] = {"lines": src.count("\n"), "n_functions": len(funcs),
                      "max_function_lines": int(longest[1]), "max_function": longest[0],
                      "n_toplevel_statements": int(n_top), "n_abs_paths": int(n_abs)}
    return out


def _top(tree):
    funcs, consts = {}, {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = ast.dump(node)
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            consts[node.targets[0].id] = ast.dump(node.value)
    return funcs, consts


def verbatim(core_path, source_path, required=()):
    """Every function and constant of the core module is identical to the one of the same name
    in the source script, and the required names are all there."""
    with open(core_path, "r", encoding="utf-8") as f:
        core_f, core_c = _top(ast.parse(f.read()))
    with open(source_path, "r", encoding="utf-8") as f:
        src_f, src_c = _top(ast.parse(f.read()))
    errors = []
    for kind, mine, theirs in (("function", core_f, src_f), ("constant", core_c, src_c)):
        for name in sorted(mine):
            if name not in theirs:
                errors.append({"rule": "NOT_IN_SOURCE", "line": 0, "msg": "{} {}".format(kind, name)})
            elif mine[name] != theirs[name]:
                errors.append({"rule": "DIFFERS", "line": 0, "msg": "{} {}".format(kind, name)})
    for name in required:
        if name not in core_f and name not in core_c:
            errors.append({"rule": "MISSING", "line": 0, "msg": name})
    return {"errors": errors, "n_functions": len(core_f), "n_constants": len(core_c)}


def _cli(argv):
    if len(argv) not in (2, 3) or argv[0] not in ("driver", "core"):
        print(__doc__)
        return 2
    res = lint_file(argv[1], argv[0])
    if len(argv) == 3:
        res["verbatim"] = verbatim(argv[1], argv[2])
        res["errors"] = res["errors"] + res["verbatim"]["errors"]
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 1 if res["errors"] else 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
