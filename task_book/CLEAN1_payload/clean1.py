# -*- coding: utf-8 -*-
"""CLEAN1 -- census of the old task scripts, install check of the task kit, check of the FND6c port.

Run only as: "<PY>" -B "<OUT>\\clean1.py" --step <S1 | S2 | S3 | S4>
"""
import ast
import collections
import hashlib
import json
import os
import re
import sys
import time

ROOT = os.environ.get("OTUS_PROGRAM_ROOT") or r"C:\Users\AhrixMarin\Desktop\otus_program"
P_LIB = os.path.join(ROOT, "src", "otus_analysis", "taskkit")
sys.path.insert(0, P_LIB)

import lint as L        # noqa: E402
import selftest         # noqa: E402
import taskkit as T     # noqa: E402

P_OUT = os.path.join(ROOT, "studies", "CLEAN1")
P_AUDIT = os.path.join(ROOT, "_audit")
P_LEGACY = os.path.join(ROOT, "scripts", "otus_fastsim", "code")
P_OLD = os.path.join(ROOT, "_audit", "FND6c")
P_OLDPY = os.path.join(P_OLD, "fnd6c.py")
P_PORT = os.path.join(P_OUT, "port")
P_PORT_OUT = os.path.join(P_PORT, "out")
P_CORE = os.path.join(P_PORT, "fnd6c_core.py")
P_DRIVER = os.path.join(P_PORT, "fnd6c_port.py")
TASK = T.Task("CLEAN1", P_OUT, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_S2 = TASK.path("CENSUS.json")
P_S3 = TASK.path("S3_port.json")

P_INPUTS = (
    ("KIT", os.path.join(P_LIB, "taskkit.py"), "2ab442b8c6b066cfbbc04a83aa968d4f5b463f8b1ab1c6e36f6638690ea80bc1"),
    ("LINT", os.path.join(P_LIB, "lint.py"), "129b1c47d7e73c36fd3369e55e6c0fa4aae081f14ed9c4fc2ebed06d7bde30db"),
    ("SELFTEST", os.path.join(P_LIB, "selftest.py"), "3327d46f589db9c5b4987daec451be0042dc0f12afa9f7534588941e0665cdcf"),
    ("INIT", os.path.join(P_LIB, "__init__.py"), "5751ee24feef4eaaa199408a074c6121ba5c77dd25b463fcc41c254ccd74d76d"),
    ("PKG_INIT", os.path.join(ROOT, "src", "otus_analysis", "__init__.py"), "5b6f23da0732ab9469245b37619142e565c1239ba2150ac065dd6355bf623efd"),
    ("GITIGNORE", os.path.join(ROOT, ".gitignore"), "7ea04d7f5bba721dbacbd30ec98e26b0c3bd03ed14b9f307753be55a7875bb14"),
    ("OLDPY", P_OLDPY, "ad1cbaaf00665859381ef4034f112ea083aa478dc4be20da802ef7fa0d84b1f6"),
    ("OLD_S1", os.path.join(P_OLD, "S1_checks.json"), "6aea738273fe862bb33b5e99a6af401d897b8a5aeedde23493e32edf4706e619"),
    ("OLD_SMOKE", os.path.join(P_OLD, "S2_smoke.json"), "7c208f1e28408f66bcc89fbff98ba519284bed2a24094c0b1db706e9deea3884"),
)

CORE_NAMES = (
    "N_BOOT_F", "SEED_BOOT_F", "SEED_FAKE", "N_STAND", "SEED_STAND", "INJ_F", "SLOPE_F",
    "load_curves", "world_f", "kernel_center", "injected_pt", "pair_index", "fill_w", "boot_weights",
    "model_replicas", "f_sample", "paired_scans", "standin_sample", "standin_summary", "closed",
    "evaluate_f", "known_answers_f",
)
IGNORE_KEYS = ("script_sha256", "wall_s", "env", "frozen")
IGNORE_PATHS = ("K1/inputs/NPY",)
MAX_PORT_FIXES = 3
LEGACY_WORDS = ("probe", "dbg", "debug", "diag", "fix", "patch", "smoke", "inspect", "peek", "check")
DEMO_A = "import hashlib\n\n\ndef sha256_file(p):\n    return hashlib.sha256(open(p, 'rb').read()).hexdigest()\n\n\ndef work(x):\n    return x + 1\n"
DEMO_B = "import hashlib\n\n\ndef sha256_file(path):\n    h = hashlib.sha256()\n    h.update(open(path, 'rb').read())\n    return h.hexdigest()\n\n\ndef work(x):\n    return x + 1\n\n\nNAME = 'demo_a.py'\n"


# ---------------------------------------------------------------------------
# Census
# ---------------------------------------------------------------------------

def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def scan_script(path):
    """Size, functions and rule violations of one script (the rules of lint.py, driver role)."""
    src = read_text(path)
    row = {"lines": src.count("\n"), "parse_ok": True, "functions": [], "plumbing_defined": [],
           "rules": {}, "n_functions": 0, "max_function_lines": 0, "max_function": ""}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        row["parse_ok"] = False
        return row, src
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            body = ast.dump(ast.Module(body=node.body, type_ignores=[]))
            row["functions"].append([node.name, hashlib.md5(body.encode("utf-8")).hexdigest()[:10],
                                     int(node.end_lineno - node.lineno + 1)])
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in L.PLUMBING_NAMES:
            row["plumbing_defined"].append(node.name)
    res = L.lint_file(path, "driver")
    row["rules"] = dict(collections.Counter(e["rule"] for e in res["errors"] + res["warnings"]))
    row["n_functions"] = len(row["functions"])
    if row["functions"]:
        top = max(row["functions"], key=lambda f: f[2])
        row["max_function_lines"], row["max_function"] = int(top[2]), top[0]
    return row, src


def list_scripts(root, nested):
    """Relative paths of the .py files: one level below root when nested, else directly in root.
    The directory of this task is left out."""
    out = []
    for entry in sorted(os.listdir(root)):
        path = os.path.join(root, entry)
        if os.path.abspath(path) == os.path.abspath(P_OUT):
            continue
        if nested and os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if name.endswith(".py") and os.path.isfile(os.path.join(path, name)):
                    out.append(entry + "/" + name)
        elif not nested and entry.endswith(".py") and os.path.isfile(path):
            out.append(entry)
    return out


def families(rows, min_copies):
    """Functions that share a name across scripts: copies, distinct bodies, lines."""
    by_name = collections.defaultdict(list)
    for rel, row in rows.items():
        for name, digest, n in row["functions"]:
            by_name[name].append((rel, digest, n))
    fams = []
    for name, lst in by_name.items():
        if name != "main" and len(lst) >= min_copies:
            fams.append({"name": name, "copies": len(lst), "distinct_bodies": len(set(d for _, d, _ in lst)),
                         "lines": int(sum(n for _, _, n in lst)),
                         "plumbing": bool(name in L.PLUMBING_NAMES)})
    fams.sort(key=lambda f: (-f["copies"], f["name"]))
    return fams


def references(rows, sources):
    """Which other scripts each script names in a string (the frozen scripts it loads)."""
    base = collections.defaultdict(list)
    for rel in rows:
        base[rel.split("/")[-1]].append(rel)
    graph = {}
    for rel, src in sources.items():
        found = set(re.findall(r"[\"'\\/]([A-Za-z0-9_\-]+\.py)[\"']", src))
        deps = sorted(t for name in found if len(base.get(name, [])) == 1 for t in base[name] if t != rel)
        if deps:
            graph[rel] = deps
    return graph


def chain_depth(graph):
    memo = {}

    def depth(node, seen):
        if node in memo:
            return memo[node]
        best = 0
        for dep in graph.get(node, []):
            if dep not in seen:
                best = max(best, 1 + depth(dep, seen | {dep}))
        memo[node] = best
        return best

    depths = {node: depth(node, {node}) for node in graph}
    return depths


def overlap(a, b):
    """Share of the non-blank lines two texts have in common (2 * shared / total)."""
    ca = collections.Counter(x.strip() for x in a.split("\n") if x.strip())
    cb = collections.Counter(x.strip() for x in b.split("\n") if x.strip())
    total = sum(ca.values()) + sum(cb.values())
    return 2.0 * sum((ca & cb).values()) / total if total else 0.0


def reruns(rows, sources):
    """Each rerun directory (name with -r) against its base directory: main script against main script."""
    main = {}
    for rel, row in rows.items():
        d = rel.split("/")[0]
        if d not in main or row["lines"] > rows[main[d]]["lines"]:
            main[d] = rel
    out = []
    for d in sorted(main):
        m = re.match(r"^(.+)-r\d*$", d)
        if m and m.group(1) in main:
            out.append({"rerun": main[d], "base": main[m.group(1)], "lines": rows[main[d]]["lines"],
                        "overlap": round(overlap(sources[main[d]], sources[main[m.group(1)]]), 4)})
    return out


def fixes_schemas(root):
    """Shape of every FIXES.json one level below root."""
    out = {}
    for entry in sorted(os.listdir(root)):
        path = os.path.join(root, entry, "FIXES.json")
        if not os.path.isfile(path):
            continue
        try:
            data = T.load_json(path)
        except ValueError:
            out[entry] = {"schema": "unreadable", "n_entries": None}
            continue
        if isinstance(data, list):
            out[entry] = {"schema": "list", "n_entries": len(data)}
        elif isinstance(data, dict):
            n = sum(len(v) for v in data.values() if isinstance(v, list))
            out[entry] = {"schema": "dict:" + ",".join(sorted(str(k) for k in data)), "n_entries": int(n)}
        else:
            out[entry] = {"schema": type(data).__name__, "n_entries": None}
    return out


def totals(rows, fams):
    rule_scripts, rule_hits = collections.Counter(), collections.Counter()
    for row in rows.values():
        for rule, n in row["rules"].items():
            rule_scripts[rule] += 1
            rule_hits[rule] += n
    dup = [f for f in fams if f["copies"] >= 4]
    lines = int(sum(r["lines"] for r in rows.values()))
    return {"n_scripts": len(rows), "lines": lines,
            "n_parse_fail": int(sum(1 for r in rows.values() if not r["parse_ok"])),
            "n_functions": int(sum(r["n_functions"] for r in rows.values())),
            "n_families_ge4": len(dup), "lines_in_families_ge4": int(sum(f["lines"] for f in dup)),
            "n_families_ge2": len(fams), "lines_in_families_ge2": int(sum(f["lines"] for f in fams)),
            "plumbing_definitions": int(sum(len(r["plumbing_defined"]) for r in rows.values())),
            "scripts_defining_plumbing": int(sum(1 for r in rows.values() if r["plumbing_defined"])),
            "max_function_lines": int(max([r["max_function_lines"] for r in rows.values()] or [0])),
            "scripts_with_function_over_limit": int(rule_scripts.get("LONG_FUNCTION", 0)),
            "rule_scripts": dict(rule_scripts), "rule_hits": dict(rule_hits)}


def census_tree(root, nested):
    rows, sources = {}, {}
    for rel in list_scripts(root, nested):
        rows[rel], sources[rel] = scan_script(os.path.join(root, *rel.split("/")))
    fams = families(rows, 2)
    graph = references(rows, sources)
    depths = chain_depth(graph)
    out = {"totals": totals(rows, fams), "families": [f for f in fams if f["copies"] >= 4],
           "graph": graph, "max_chain_depth": int(max(list(depths.values()) or [0])),
           "n_scripts_loading_others": len(graph),
           "scripts": {rel: {k: v for k, v in row.items() if k != "functions"} for rel, row in rows.items()}}
    if nested:
        out["reruns"] = reruns(rows, sources)
        out["fixes"] = fixes_schemas(root)
    else:
        out["name_words"] = {w: int(sum(1 for rel in rows if w in rel.lower())) for w in LEGACY_WORDS}
        stems = collections.Counter(re.sub(r"\d+$", "", rel[:-3]) for rel in rows)
        out["numbered_groups"] = int(sum(1 for n in stems.values() if n >= 2))
        out["files_in_numbered_groups"] = int(sum(n for n in stems.values() if n >= 2))
    return out


def census_demo(work):
    """Known answer of the census on a made-up tree of three scripts."""
    root = os.path.join(work, "census_demo")
    for d, name, text in (("X1", "demo_a.py", DEMO_A), ("X1-r", "demo_b.py", DEMO_B), ("X2", "demo_c.py", DEMO_A)):
        os.makedirs(os.path.join(root, d), exist_ok=True)
        with open(os.path.join(root, d, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    T.write_json(os.path.join(root, "X1", "FIXES.json"), {"n_changes": 1, "changes": [{"n": 1}]})
    T.write_json(os.path.join(root, "X2", "FIXES.json"), [{"n": 1}, {"n": 2}])
    c = census_tree(root, True)
    fam = {f["name"]: [f["copies"], f["distinct_bodies"]] for f in families(
        {rel: scan_script(os.path.join(root, *rel.split("/")))[0] for rel in list_scripts(root, True)}, 2)}
    return [c["totals"]["n_scripts"], c["totals"]["plumbing_definitions"], fam.get("sha256_file"), fam.get("work"),
            c["graph"], len(c["reruns"]), c["reruns"][0]["base"] if c["reruns"] else None,
            c["fixes"]["X1"]["schema"], c["fixes"]["X2"], c["totals"]["rule_scripts"].get("PLUMBING")]


DEMO_WANT = [3, 3, [3, 2], [3, 1], {"X1-r/demo_b.py": ["X1/demo_a.py"]}, 1, "X1/demo_a.py",
             "dict:changes,n_changes", {"schema": "list", "n_entries": 2}, 3]


# ---------------------------------------------------------------------------
# Comparison of two JSON trees
# ---------------------------------------------------------------------------

def compare(old, new, path, acc):
    """Every leaf of old must be in new with the same value.  acc collects the differences."""
    if path in IGNORE_PATHS:
        return
    if isinstance(old, dict):
        if not isinstance(new, dict):
            acc["diffs"].append(path + " (type)")
            return
        for k, v in old.items():
            if k in IGNORE_KEYS:
                continue
            sub = path + "/" + k if path else k
            if sub in IGNORE_PATHS:
                continue
            if k not in new:
                acc["missing"].append(sub)
            else:
                compare(v, new[k], sub, acc)
        return
    if isinstance(old, list):
        if not isinstance(new, list) or len(new) != len(old):
            acc["diffs"].append(path + " (list length or type)")
            return
        for i, v in enumerate(old):
            compare(v, new[i], "{}/{}".format(path, i), acc)
        return
    acc["n_leaves"] += 1
    if old == new and type(old) is type(new):
        return
    num = (int, float)
    if isinstance(old, num) and isinstance(new, num) and not isinstance(old, bool) and not isinstance(new, bool):
        if old == new:
            return
        acc["max_abs_diff"] = max(acc["max_abs_diff"], abs(float(old) - float(new)))
    acc["diffs"].append(path)


def compare_files(old_path, new_path):
    acc = {"n_leaves": 0, "diffs": [], "missing": [], "max_abs_diff": 0.0, "present": os.path.isfile(new_path)}
    if acc["present"]:
        compare(T.load_json(old_path), T.load_json(new_path), "", acc)
    out = {"present": acc["present"], "n_leaves": acc["n_leaves"], "n_diff": len(acc["diffs"]),
           "n_missing": len(acc["missing"]), "max_abs_diff": acc["max_abs_diff"],
           "first_diffs": acc["diffs"][:10], "first_missing": acc["missing"][:10]}
    out["equal"] = bool(out["present"] and out["n_leaves"] > 0 and out["n_diff"] == 0 and out["n_missing"] == 0)
    return out


COMPARE_WANT = [3, 1, 1, 0.5, True]


def compare_demo():
    """Known answer of the comparison."""
    acc = {"n_leaves": 0, "diffs": [], "missing": [], "max_abs_diff": 0.0}
    compare({"a": 1, "b": [1.0, 2.5], "wall_s": 3.0, "c": {"d": "x"}, "K1": {"inputs": {"NPY": 1}}},
            {"a": 1, "b": [1, 3.0], "wall_s": 9.0, "extra": 0, "K1": {"inputs": {}}}, "", acc)
    same = {"n_leaves": 0, "diffs": [], "missing": [], "max_abs_diff": 0.0}
    compare({"x": [None, True, "s", 2]}, {"x": [None, True, "s", 2]}, "", same)
    return [acc["n_leaves"], len(acc["diffs"]), len(acc["missing"]), acc["max_abs_diff"],
            bool(same["n_leaves"] == 4 and not same["diffs"] and not same["missing"])]


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def run_s1():
    t0 = time.time()
    k1 = T.check_inputs(P_INPUTS)
    st = selftest.run(TASK.path("selftest_work"))
    me = L.lint_file(TASK.frozen_files[0], "driver")
    demo = census_demo(TASK.path("selftest_work"))
    cmp_demo = compare_demo()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy",)), "K1": k1,
           "K2": {"n": st["n"], "n_pass": st["n_pass"], "tests": st["tests"], "pass": bool(st["pass"])},
           "K3": {"errors": me["errors"], "warnings": me["warnings"], "metrics": me["metrics"],
                  "pass": bool(not me["errors"] and not me["warnings"])},
           "K4": {"got": demo, "want": DEMO_WANT, "pass": bool(demo == DEMO_WANT)},
           "K5": {"got": cmp_demo, "want": COMPARE_WANT, "pass": bool(cmp_demo == COMPARE_WANT)}}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={} 自测 {}/{}".format(
        out["all_pass"], out["criteria"], st["n_pass"], st["n"])}


def run_s2():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    out = {"audit": census_tree(P_AUDIT, True), "legacy": census_tree(P_LEGACY, False),
           "limits": {"max_function_lines": L.MAX_FUNCTION_LINES}, "plumbing_names": list(L.PLUMBING_NAMES),
           "script_sha256": TASK.script_sha256()}
    out["wall_s"] = time.time() - t0
    T.write_json(P_S2, out)
    a, g = out["audit"]["totals"], out["legacy"]["totals"]
    return {"json": P_S2, "summary": "_audit {} 个脚本 {} 行；code {} 个脚本 {} 行".format(
        a["n_scripts"], a["lines"], g["n_scripts"], g["lines"])}


def port_lint():
    have_core, have_drv = os.path.isfile(P_CORE), os.path.isfile(P_DRIVER)
    out = {"core_present": have_core, "driver_present": have_drv, "errors": [], "warnings": [], "metrics": {}}
    if have_core:
        res = L.lint_file(P_CORE, "core")
        verb = L.verbatim(P_CORE, P_OLDPY, CORE_NAMES)
        out["errors"] += [dict(e, file="core") for e in res["errors"] + verb["errors"]]
        out["warnings"] += [dict(w, file="core") for w in res["warnings"]]
        out["metrics"]["core"] = dict(res["metrics"], n_verbatim_functions=verb["n_functions"],
                                      n_verbatim_constants=verb["n_constants"])
    if have_drv:
        res = L.lint_file(P_DRIVER, "driver")
        out["errors"] += [dict(e, file="driver") for e in res["errors"]]
        out["warnings"] += [dict(w, file="driver") for w in res["warnings"]]
        out["metrics"]["driver"] = res["metrics"]
        src = read_text(P_DRIVER)
        out["names_fnd5n"] = bool("fnd5n" in src.lower())
        out["imports_kit"] = bool(re.search(r"^import taskkit as T\s*(#.*)?$", src, re.M))
        out["imports_core"] = bool(re.search(r"^import fnd6c_core as K\s*(#.*)?$", src, re.M))
    return out


def run_s3():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    lint = port_lint()
    cmp1 = compare_files(os.path.join(P_OLD, "S1_checks.json"), os.path.join(P_PORT_OUT, "S1_checks.json"))
    cmp2 = compare_files(os.path.join(P_OLD, "S2_smoke.json"), os.path.join(P_PORT_OUT, "S2_smoke.json"))
    port_task = T.Task("PORT", P_PORT, [])
    n_fix = port_task.fixes()["n"]
    structure = bool(lint["core_present"] and lint["driver_present"] and not lint["errors"]
                     and lint.get("imports_kit") and lint.get("imports_core") and not lint.get("names_fnd5n"))
    numbers = bool(cmp1["equal"] and cmp2["equal"])
    if structure and numbers and n_fix <= MAX_PORT_FIXES:
        verdict = "P1" if not lint["warnings"] else "P2"
    else:
        verdict = "P3"
    old_lines = read_text(P_OLDPY).count("\n")
    out = {"lint": lint, "compare_S1": cmp1, "compare_smoke": cmp2, "n_port_fixes": int(n_fix),
           "structure_ok": structure, "numbers_equal": numbers, "verdict": verdict,
           "lines": {"old": int(old_lines), "core": T.get(lint, "metrics", "core", "lines"),
                     "driver": T.get(lint, "metrics", "driver", "lines")},
           "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_S3, out)
    return {"json": P_S3, "summary": "verdict={} 结构={} 数字相同={} 规则错误 {} 警告 {} 修正 {}".format(
        verdict, structure, numbers, len(lint["errors"]), len(lint["warnings"]), n_fix)}


def census_lines(c):
    """Closing block lines for the census (c: CENSUS.json or None)."""
    ok = c is not None
    a = T.get(c, "audit", "totals", default={}) or {}
    g = T.get(c, "legacy", "totals", default={}) or {}
    rs = a.get("rule_scripts", {})
    rr = T.get(c, "audit", "reruns", default=[]) or []
    fx = T.get(c, "audit", "fixes", default={}) or {}
    mean_ov = sum(r["overlap"] for r in rr) / len(rr) if rr else None
    words = T.get(c, "legacy", "name_words", default={}) or {}
    return [
        "S2 _audit：脚本 {} 个，共 {} 行，函数 {} 个；解析失败 {} 个".format(
            T.cell(ok, a.get("n_scripts")), T.cell(ok, a.get("lines")), T.cell(ok, a.get("n_functions")),
            T.cell(ok, a.get("n_parse_fail"))),
        "S2 _audit 重复：同名函数出现在 4 个以上脚本的有 {} 组，共 {} 行；2 个以上的 {} 组，共 {} 行".format(
            T.cell(ok, a.get("n_families_ge4")), T.cell(ok, a.get("lines_in_families_ge4")),
            T.cell(ok, a.get("n_families_ge2")), T.cell(ok, a.get("lines_in_families_ge2"))),
        "S2 _audit 公共函数自己重写：{} 处，分布在 {} 个脚本".format(
            T.cell(ok, a.get("plumbing_definitions")), T.cell(ok, a.get("scripts_defining_plumbing"))),
        "S2 _audit 各规则涉及的脚本数：手写载入 {}；改动已载入模块 {}；百分号格式化 {}；多个绝对路径 {}；裸 except {}；函数超过 {} 行 {}（最长 {} 行）".format(
            T.cell(ok, rs.get("IMPORTLIB", 0)), T.cell(ok, rs.get("PATCH", 0)), T.cell(ok, rs.get("PERCENT", 0)),
            T.cell(ok, rs.get("PATH", 0)), T.cell(ok, rs.get("BARE_EXCEPT", 0)),
            T.cell(ok, T.get(c, "limits", "max_function_lines")), T.cell(ok, rs.get("LONG_FUNCTION", 0)),
            T.cell(ok, a.get("max_function_lines"))),
        "S2 _audit 脚本互相载入：{} 个脚本点名了别的脚本，最长的链 {} 层；重跑目录 {} 个，与原脚本相同的行平均占 {}".format(
            T.cell(ok, T.get(c, "audit", "n_scripts_loading_others")), T.cell(ok, T.get(c, "audit", "max_chain_depth")),
            T.cell(ok, len(rr)), T.cell(ok, mean_ov, "{:.3f}")),
        "S2 _audit 的 FIXES.json：{} 个文件，{} 种写法".format(
            T.cell(ok, len(fx)), T.cell(ok, len(set(v["schema"] for v in fx.values())))),
        "S2 scripts/otus_fastsim/code：脚本 {} 个，共 {} 行；4 个以上脚本同名的函数 {} 组，共 {} 行；文件名含 probe {}、dbg 或 debug {}、diag {}、fix 或 patch {}；带编号的同名文件 {} 组 {} 个".format(
            T.cell(ok, g.get("n_scripts")), T.cell(ok, g.get("lines")), T.cell(ok, g.get("n_families_ge4")),
            T.cell(ok, g.get("lines_in_families_ge4")), T.cell(ok, words.get("probe")),
            T.cell(ok, words.get("dbg", 0) + words.get("debug", 0) if ok else None), T.cell(ok, words.get("diag")),
            T.cell(ok, words.get("fix", 0) + words.get("patch", 0) if ok else None),
            T.cell(ok, T.get(c, "legacy", "numbered_groups")), T.cell(ok, T.get(c, "legacy", "files_in_numbered_groups"))),
    ]


def port_lines(p):
    """Closing block lines for the port (p: S3_port.json or None)."""
    ok = p is not None
    both = bool(T.get(p, "compare_S1", "present") and T.get(p, "compare_smoke", "present"))
    errs = T.get(p, "lint", "errors", default=[]) or []
    return [
        "S3 移植判读：{}（P1 = 数字全同、规则无错误无警告；P2 = 数字全同、无错误、有警告；P3 = 其余）".format(
            T.cell(ok, T.get(p, "verdict"))),
        "S3 数字：S1 比了 {} 项，不同 {}，缺 {}；冒烟比了 {} 项，不同 {}，缺 {}；最大绝对差 {}".format(
            T.cell(ok, T.get(p, "compare_S1", "n_leaves")), T.cell(ok, T.get(p, "compare_S1", "n_diff")),
            T.cell(ok, T.get(p, "compare_S1", "n_missing")), T.cell(ok, T.get(p, "compare_smoke", "n_leaves")),
            T.cell(ok, T.get(p, "compare_smoke", "n_diff")), T.cell(ok, T.get(p, "compare_smoke", "n_missing")),
            T.cell(ok, max(T.get(p, "compare_S1", "max_abs_diff", default=0.0),
                           T.get(p, "compare_smoke", "max_abs_diff", default=0.0)) if both else None, "{:.3e}")),
        "S3 规则：错误 {} 条（{}），警告 {} 条；移植的修正 {} 次（上限 {}）".format(
            T.cell(ok, len(errs)), T.cell(ok, ",".join(sorted(set(e["rule"] for e in errs))) or "无"),
            T.cell(ok, len(T.get(p, "lint", "warnings", default=[]) or [])),
            T.cell(ok, T.get(p, "n_port_fixes")), MAX_PORT_FIXES),
        "S3 行数：原脚本 {}；移植后 core {} + driver {}（driver 只含 S1 与冒烟）；driver 最长函数 {} 行".format(
            T.cell(ok, T.get(p, "lines", "old")), T.cell(ok, T.get(p, "lines", "core")),
            T.cell(ok, T.get(p, "lines", "driver")),
            T.cell(ok, T.get(p, "lint", "metrics", "driver", "max_function_lines"))),
    ]


def run_s4():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    c = T.load_json(P_S2) if os.path.exists(P_S2) else None
    p = T.load_json(P_S3) if os.path.exists(P_S3) else None
    done = TASK.steps_done([P_S1, P_S2, P_S3]) + 1
    frozen = bool(s1 is not None and s1.get("frozen") == TASK.hashes())
    walls = [T.get(x, "wall_s") for x in (s1, c, p)]
    lines = [
        "CLEAN1 收尾：完成 {}/4；clean1.py 与 S1 记录的 sha256 相同 {}".format(done, T.yes_no(frozen)),
        "S1：输入 {} 项 sha256 {}；工具包自测 {}/{}；本脚本过规则检查 {}；普查已知答案 {}；比较已知答案 {}；all_pass {}".format(
            len(P_INPUTS), T.cell(s1 is not None, T.get(s1, "K1", "pass"), word=T.yes_no),
            T.cell(s1 is not None, T.get(s1, "K2", "n_pass")), T.cell(s1 is not None, T.get(s1, "K2", "n")),
            T.cell(s1 is not None, T.get(s1, "K3", "pass"), word=T.yes_no),
            T.cell(s1 is not None, T.get(s1, "K4", "pass"), word=T.yes_no),
            T.cell(s1 is not None, T.get(s1, "K5", "pass"), word=T.yes_no),
            T.cell(s1 is not None, T.get(s1, "all_pass"), word=T.yes_no)),
    ]
    lines += census_lines(c) + port_lines(p)
    lines.append("墙钟 S1 {} s，S2 {} s，S3 {} s；OUT 下文件：{}".format(
        T.cell(s1 is not None, walls[0], "{:.1f}"), T.cell(c is not None, walls[1], "{:.1f}"),
        T.cell(p is not None, walls[2], "{:.1f}"), ", ".join(TASK.out_files(exclude=(os.path.basename(TASK.block_path),)))))
    text = TASK.write_block(lines)
    print(text)
    return {"json": TASK.block_path, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "九项 sha256 相符；工具包自测全过；本脚本规则检查无错误无警告；普查与比较的已知答案相符；all_pass 为真",
    "S2": "CENSUS.json 写出，含 audit 与 legacy 两部分",
    "S3": "S3_port.json 写出，含 lint、compare_S1、compare_smoke、verdict",
    "S4": "CLEAN1_CLOSING_BLOCK.txt 写出，14 行",
}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, {"S1": run_s1, "S2": run_s2, "S3": run_s3, "S4": run_s4}, EXPECT))
