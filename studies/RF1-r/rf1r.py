# -*- coding: utf-8 -*-
"""RF1-r -- inventory of the four old folders and a first classification of every code file.

Run only as: "<PY>" -B "<OUT>\\rf1r.py" --step <S1 | S2 | S3 | S4>
Reads the old folders (nothing is changed there); writes index\\*.csv and studies\\RF1-r\\*.

Rerun of RF1.  RF1 stopped in S2 at a file named "nul" (a device name on Windows).  Every file is now
reached through the extended-length prefix (raw()), and S1 has a known answer for that case (K5).
"""
import ast
import collections
import csv
import hashlib
import os
import re
import sys
import time

ROOT = os.environ.get("OTUS_PROGRAM_ROOT") or r"C:\Users\AhrixMarin\Desktop\otus_program"
P_KIT = os.path.join(ROOT, "src", "otus_analysis", "taskkit")
sys.path.insert(0, P_KIT)

import lint as L        # noqa: E402
import taskkit as T     # noqa: E402

TASK = T.Task("RF1-r", os.path.join(ROOT, "studies", "RF1-r"), [os.path.abspath(__file__)])
P_INDEX = os.path.join(ROOT, "index")
P_INV = os.path.join(P_INDEX, "FILE_INVENTORY.csv")
P_CODE = os.path.join(P_INDEX, "CODE_INDEX.csv")
P_DATA = os.path.join(P_INDEX, "DATA_CANDIDATES.csv")
P_CLAIMS = os.path.join(ROOT, "CLAIMS_REGISTRY.csv")
P_S1 = TASK.path("S1_checks.json")
P_S2 = TASK.path("S2_inventory.json")
P_S3 = TASK.path("S3_classify.json")

P_INPUTS = (
    ("KIT", os.path.join(P_KIT, "taskkit.py"), "2ab442b8c6b066cfbbc04a83aa968d4f5b463f8b1ab1c6e36f6638690ea80bc1"),
    ("LINT", os.path.join(P_KIT, "lint.py"), "129b1c47d7e73c36fd3369e55e6c0fa4aae081f14ed9c4fc2ebed06d7bde30db"),
)
TREES = ("otus", "dimuon_anchor", "otus_fastsim", "_audit")
SKIP_DIRS = (".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".ipynb_checkpoints")
SCRATCH_DIRS = ("tmp", "work", "logs", "archive", "legacy", "release_backup", "_retired_launchers",
                "_build", "dryrun_repo")
CODE_EXT = {".py": "", ".ipynb": "notebook", ".cc": "native", ".cpp": "native", ".h": "native",
            ".sh": "shell", ".ps1": "shell", ".cmd": "shell", ".bat": "shell"}
DATA_EXT = (".npz", ".npy", ".root", ".h5", ".hdf5", ".hepmc", ".lhe", ".parquet", ".onnx", ".pt", ".pkl", ".gz")
PROBE_WORDS = ("probe", "dbg", "debug", "diag", "inspect", "peek", "smoke", "scratch")
TOPICS = (
    ("ml", r"torch\.optim|nn\.Module|\.backward\("),
    ("sim", r"pythia|mg5|madgraph|delphes|hepmc|\.lhe"),
    ("fit", r"minimize|curve_fit|least_squares|iminuit|chi2"),
    ("kinematics", r"pair_mass|inv_mass|invariant_mass|mass_of"),
    ("resample", r"bootstrap|poisson\("),
    ("response", r"kernel|quantile|resolution|response"),
    ("anchor", r"anchor"),
    ("closure", r"closure|inject"),
    ("export", r"onnx"),
    ("opendata", r"uproot|opendata|eos"),
    ("lit", r"arxiv|inspire|crossref|semantic"),
)
INV_COLS = ("tree", "path", "ext", "size", "mtime", "sha256")
CODE_COLS = ("tree", "path", "area", "role", "topics", "lines", "n_functions", "in_package", "n_used_by",
             "near_claim", "n_same_name", "duplicate_of", "proposed", "decided", "new_path")
DATA_COLS = ("tree", "dir", "kind", "n_files", "bytes", "gb", "exts", "bytes_also_elsewhere")


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def raw(path):
    """An absolute Windows path with the extended-length prefix: a file named nul or con is then a file."""
    if os.name == "nt" and not path.startswith("\\\\?\\"):
        return "\\\\?\\" + path.replace("/", "\\")
    return path


def walk_tree(root, tree):
    """Rows of every file under root (path relative to the parent of root, with /), and the skipped directories."""
    rows, skipped = [], []
    top = raw(root)
    cut = len(raw(os.path.dirname(root))) + 1
    real_root = os.path.realpath(top)
    for cur, dirs, files in os.walk(top):
        keep = []
        for d in sorted(dirs):
            full = os.path.join(cur, d)
            rel = full[cut:].replace(os.sep, "/")
            inside = os.path.realpath(full).startswith(real_root)
            if d in SKIP_DIRS or not inside:
                skipped.append({"path": rel, "why": "name" if d in SKIP_DIRS else "points outside"})
            else:
                keep.append(d)
        dirs[:] = keep
        for name in sorted(files):
            full = os.path.join(cur, name)
            row = {"tree": tree, "path": full[cut:].replace(os.sep, "/"),
                   "ext": os.path.splitext(name)[1].lower(), "size": "", "mtime": "", "sha256": ""}
            try:
                st = os.stat(full)
                row["size"] = int(st.st_size)
                row["mtime"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(st.st_mtime))
                row["sha256"] = T.sha256_file(full)
            except OSError as exc:
                row["sha256"] = "unreadable:" + type(exc).__name__
            rows.append(row)
    return rows, skipped


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in cols})
    os.replace(tmp, path)
    return T.sha256_file(path)


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def area_of(parts):
    """"scratch" when a parent directory is a working or archive directory, else "main"."""
    for p in parts[1:-1]:
        if p in SCRATCH_DIRS or p.startswith("tmp_"):
            return "scratch"
    return "main"


def scan_code(path, src):
    """What one Python source tells about itself: role, topics, sizes, what it imports and names."""
    name = os.path.basename(path)
    parts = path.split("/")
    out = {"role": "unparsed", "topics": "", "lines": src.count("\n"), "n_functions": 0,
           "imports": set(), "named": set(re.findall(r"[\"'\\/]([A-Za-z0-9_\-]+\.py)[\"']", src))}
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return out
    has_main, top_calls, has_def, uses_mpl = False, 0, False, False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            has_def = True
            out["n_functions"] += 1 if isinstance(node, ast.FunctionDef) else 0
        if isinstance(node, ast.Import):
            out["imports"].update(a.name.split(".")[-1] for a in node.names)
            uses_mpl = uses_mpl or any(a.name.split(".")[0] == "matplotlib" for a in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            out["imports"].add(node.module.split(".")[-1])
            out["imports"].update(a.name for a in node.names)
            uses_mpl = uses_mpl or node.module.split(".")[0] == "matplotlib"
    for node in tree.body:
        if isinstance(node, ast.If) and "__name__" in ast.dump(node.test):
            has_main = True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            top_calls += 1
    low = name.lower()
    if low.startswith("test_") or low.endswith("_test.py") or low == "conftest.py" or "tests" in parts[:-1]:
        out["role"] = "test"
    elif uses_mpl:
        out["role"] = "plot"
    elif any(w in low for w in PROBE_WORDS) or (low.startswith("_") and low != "__init__.py"):
        out["role"] = "probe"
    elif low == "__init__.py" or (has_def and not has_main and top_calls == 0):
        out["role"] = "library"
    else:
        out["role"] = "study"
    text = src.lower()
    out["topics"] = ";".join(t for t, pat in TOPICS if re.search(pat, text))
    return out


def claim_dirs(path):
    """Directories (as written in the registry) that hold a file supporting a claim."""
    if not os.path.isfile(path):
        return set()
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        files = [row.get("support_file", "") for row in csv.DictReader(f)]
    return set(os.path.dirname(p.replace("\\", "/")) for p in files if "/" in p.replace("\\", "/"))


def propose(row):
    """First proposal for where a code file goes.  A person or a later task decides ("decided" column)."""
    if row["duplicate_of"]:
        return "discard"
    if row["tree"] == "_audit":
        return "migrate" if row["n_used_by"] > 0 else "archive"
    if row["area"] == "scratch" or row["role"] in ("probe", "unparsed"):
        return "archive"
    if row["role"] in ("library", "test") and (row["in_package"] or row["n_used_by"] > 0):
        return "migrate"
    return "review"


def n_users(paths, row):
    """Other files that use this one.  In _audit a file of the same task directory does not count."""
    here = os.path.dirname(row["path"])
    return sum(1 for u in paths if u != row["path"] and not (row["tree"] == "_audit" and os.path.dirname(u) == here))


def classify(inv, sources, claims):
    """One row of CODE_INDEX per code file.  inv: inventory rows; sources: {path: text} of the .py files."""
    code = [r for r in inv if r["ext"] in CODE_EXT]
    dirs_with_init = set(os.path.dirname(r["path"]) for r in code if os.path.basename(r["path"]) == "__init__.py")
    scans = {r["path"]: scan_code(r["path"], sources[r["path"]]) for r in code if r["ext"] == ".py"}
    users = collections.defaultdict(set)
    for path, sc in scans.items():
        tree = path.split("/")[0]
        for stem in sc["imports"]:
            users[(tree, stem + ".py")].add(path)
        for name in sc["named"]:
            users[(tree, name)].add(path)
    names = collections.Counter(os.path.basename(r["path"]) for r in code)
    order = sorted(code, key=lambda r: (area_of(r["path"].split("/")) != "main", TREES.index(r["tree"]),
                                        len(r["path"]), r["path"]))
    first = {}
    rows = []
    for r in order:
        parts = r["path"].split("/")
        sc = scans.get(r["path"], {"role": CODE_EXT[r["ext"]], "topics": "", "lines": "", "n_functions": ""})
        base = os.path.basename(r["path"])
        row = {"tree": r["tree"], "path": r["path"], "area": area_of(parts), "role": sc["role"],
               "topics": sc["topics"], "lines": sc["lines"], "n_functions": sc["n_functions"],
               "in_package": bool(os.path.dirname(r["path"]) in dirs_with_init),
               "n_used_by": n_users(users.get((r["tree"], base), set()), r),
               "near_claim": bool(any(os.path.dirname(r["path"]).endswith(d) for d in claims if d)),
               "n_same_name": names[base], "duplicate_of": "", "decided": "", "new_path": ""}
        key = r["sha256"]
        if key in first and len(key) == 64:
            row["duplicate_of"] = first[key]
        else:
            first[key] = r["path"]
        row["proposed"] = propose(row)
        rows.append(row)
    rows.sort(key=lambda x: x["path"])
    return rows


def data_kind(tree, path, ext):
    low = path.lower()
    if tree == "_audit" or "/outputs/" in low or "/results/" in low:
        return "result"
    if ext == ".root":
        return "raw"
    if ext in (".hepmc", ".lhe") or "mc_raw" in low or "/sim/" in low:
        return "sim"
    if ext in (".onnx", ".pt", ".pkl"):
        return "artifact"
    return "derived"


def data_candidates(inv):
    """Data-like files grouped by directory (three levels deep) and kind."""
    seen = collections.defaultdict(set)
    data = [r for r in inv if r["ext"] in DATA_EXT and str(r["size"]).isdigit()]
    for r in data:
        seen[r["sha256"]].add("/".join(r["path"].split("/")[:3]))
    groups = {}
    for r in data:
        d = "/".join(r["path"].split("/")[:-1][:3])
        key = (r["tree"], d, data_kind(r["tree"], r["path"], r["ext"]))
        g = groups.setdefault(key, {"tree": key[0], "dir": d, "kind": key[2], "n_files": 0, "bytes": 0,
                                    "exts": set(), "bytes_also_elsewhere": 0})
        g["n_files"] += 1
        g["bytes"] += int(r["size"])
        g["exts"].add(r["ext"])
        if len(seen[r["sha256"]]) > 1:
            g["bytes_also_elsewhere"] += int(r["size"])
    rows = []
    for g in groups.values():
        g["exts"] = " ".join(sorted(g["exts"]))
        g["gb"] = "{:.3f}".format(g["bytes"] / 1e9)
        rows.append(g)
    rows.sort(key=lambda g: -g["bytes"])
    return rows


DEMO = {
    "otus/pkg/__init__.py": "",
    "otus/pkg/kin.py": "def pair_mass(a, b):\n    return a + b\n",
    "otus/run_fit.py": "from pkg.kin import pair_mass\n\n\ndef main():\n    print(pair_mass(1, 2))\n\n\nif __name__ == '__main__':\n    main()\n",
    "otus/tmp/run_fit.py": "from pkg.kin import pair_mass\n\n\ndef main():\n    print(pair_mass(1, 2))\n\n\nif __name__ == '__main__':\n    main()\n",
    "otus/fig_one.py": "import matplotlib.pyplot as plt\nplt.plot([1])\n",
    "otus/_probe_x.py": "print(1)\n",
    "otus/tests/test_kin.py": "from pkg.kin import pair_mass\n\n\ndef test_a():\n    assert pair_mass(1, 1) == 2\n",
    "_audit/T1/t1.py": "def helper():\n    return 1\n\n\nif __name__ == '__main__':\n    helper()\n",
    "_audit/T2/t2.py": "P = 't1.py'\n\n\ndef go():\n    return P\n",
    "_audit/T2/t2_close.py": "P = 't2.py'\n\n\nif __name__ == '__main__':\n    print(P)\n",
    "otus/gen.cc": "int main() { return 0; }\n",
}
DEMO_WANT = {
    "otus/pkg/__init__.py": ["library", "main", "migrate"], "otus/pkg/kin.py": ["library", "main", "migrate"],
    "otus/run_fit.py": ["study", "main", "review"], "otus/tmp/run_fit.py": ["study", "scratch", "discard"],
    "otus/fig_one.py": ["plot", "main", "review"], "otus/_probe_x.py": ["probe", "main", "archive"],
    "otus/tests/test_kin.py": ["test", "main", "review"], "_audit/T1/t1.py": ["study", "main", "migrate"],
    "_audit/T2/t2.py": ["library", "main", "archive"], "_audit/T2/t2_close.py": ["study", "main", "archive"],
    "otus/gen.cc": ["native", "main", "review"],
}


def demo():
    """Known answer of the classification on a made-up set of eleven files."""
    inv = [{"tree": p.split("/")[0], "path": p, "ext": os.path.splitext(p)[1], "size": len(s),
            "sha256": "{:064d}".format(abs(hash(s)) % 10 ** 60)} for p, s in DEMO.items()]
    rows = classify(inv, DEMO, set())
    return {r["path"]: [r["role"], r["area"], r["proposed"]] for r in rows}


def reserved_name_check():
    """Known answer of walk_tree on a folder that holds a file named nul and an ordinary file."""
    top = TASK.path("selftest_work", "rsv")
    os.makedirs(raw(top), exist_ok=True)
    want = {}
    for name, text in (("nul", b"reserved name\n"), ("plain.txt", b"plain\n")):
        with open(raw(os.path.join(top, name)), "wb") as f:
            f.write(text)
        want["rsv/" + name] = [len(text), hashlib.sha256(text).hexdigest()]
    rows, _ = walk_tree(top, "rsv")
    got = {r["path"]: [r["size"], r["sha256"]] for r in rows}
    for name in ("nul", "plain.txt"):
        os.remove(raw(os.path.join(top, name)))
    return {"got": got, "want": want, "pass": bool(got == want)}


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def run_s1():
    t0 = time.time()
    me = L.lint_file(TASK.frozen_files[0], "driver")
    got = demo()
    trees = {t: bool(os.path.isdir(os.path.join(ROOT, t))) for t in TREES}
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(()), "K1": T.check_inputs(P_INPUTS),
           "K2": {"errors": me["errors"], "warnings": me["warnings"], "pass": bool(not me["errors"] and not me["warnings"])},
           "K3": {"got": got, "want": DEMO_WANT, "pass": bool(got == DEMO_WANT)},
           "K4": {"trees": trees, "index_dir": bool(os.path.isdir(P_INDEX)), "pass": bool(all(trees.values()) and os.path.isdir(P_INDEX))},
           "K5": reserved_name_check()}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_s2():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    rows, skipped, per_tree = [], [], {}
    for tree in TREES:
        r, s = walk_tree(os.path.join(ROOT, tree), tree)
        rows += r
        skipped += s
        per_tree[tree] = {"n_files": len(r), "bytes": int(sum(x["size"] for x in r if isinstance(x["size"], int))),
                          "n_unreadable": int(sum(1 for x in r if len(x["sha256"]) != 64))}
        print("{} files={} bytes={} ({:.0f} s)".format(tree, len(r), per_tree[tree]["bytes"], time.time() - t0))
    sha = write_csv(P_INV, INV_COLS, rows)
    out = {"per_tree": per_tree, "n_files": len(rows), "n_skipped_dirs": len(skipped), "skipped_dirs": skipped,
           "inventory_sha256": sha, "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_S2, out)
    return {"json": P_S2, "summary": "文件 {} 个，跳过目录 {} 个".format(len(rows), len(skipped))}


def cross(rows, a, b):
    table = collections.defaultdict(collections.Counter)
    for r in rows:
        table[r[a]][r[b]] += 1
    return {k: dict(v) for k, v in table.items()}


def run_s3():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    s2 = T.load_json(P_S2)
    if T.sha256_file(P_INV) != s2["inventory_sha256"]:
        raise RuntimeError("FILE_INVENTORY.csv is not the one S2 wrote")
    inv = read_csv(P_INV)
    sources = {}
    for r in inv:
        if r["ext"] == ".py":
            try:
                with open(raw(os.path.join(ROOT, *r["path"].split("/"))), "r", encoding="utf-8", errors="replace") as f:
                    sources[r["path"]] = f.read()
            except OSError:
                sources[r["path"]] = ""
    rows = classify(inv, sources, claim_dirs(P_CLAIMS))
    data = data_candidates(inv)
    kinds = collections.Counter()
    for g in data:
        kinds[g["kind"]] += g["bytes"]
    lines = collections.Counter()
    for r in rows:
        lines[r["proposed"]] += r["lines"] if isinstance(r["lines"], int) else 0
    out = {"n_code": len(rows), "by_tree_role": cross(rows, "tree", "role"), "by_tree_proposed": cross(rows, "tree", "proposed"),
           "by_tree_area": cross(rows, "tree", "area"), "lines_by_proposed": dict(lines),
           "n_distinct_code": len(rows) - sum(1 for r in rows if r["duplicate_of"]),
           "data": {"n_groups": len(data), "bytes": int(sum(g["bytes"] for g in data)), "bytes_by_kind": dict(kinds),
                    "bytes_also_elsewhere": int(sum(g["bytes_also_elsewhere"] for g in data))},
           "code_index_sha256": write_csv(P_CODE, CODE_COLS, rows),
           "data_candidates_sha256": write_csv(P_DATA, DATA_COLS, data),
           "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_S3, out)
    return {"json": P_S3, "summary": "代码文件 {} 个（内容不同的 {} 个）；数据目录 {} 组".format(
        out["n_code"], out["n_distinct_code"], len(data))}


def block_lines(s1, s2, s3):
    ok2, ok3 = s2 is not None, s3 is not None
    lines = ["RF1-r 收尾：完成 {}/4；rf1r.py 与 S1 记录的 sha256 相同 {}；S1 all_pass {}".format(
        TASK.steps_done([P_S1, P_S2, P_S3]) + 1, T.yes_no(s1 is not None and s1.get("frozen") == TASK.hashes()),
        T.cell(s1 is not None, T.get(s1, "all_pass"), word=T.yes_no))]
    for tree in TREES:
        lines.append("S2 {}：文件 {} 个，{} GB，读不了的 {} 个".format(
            tree, T.cell(ok2, T.get(s2, "per_tree", tree, "n_files")),
            T.cell(ok2, T.get(s2, "per_tree", tree, "bytes", default=0) / 1e9 if ok2 else None, "{:.2f}"),
            T.cell(ok2, T.get(s2, "per_tree", tree, "n_unreadable"))))
    lines.append("S2 合计：文件 {} 个；跳过的目录 {} 个".format(
        T.cell(ok2, T.get(s2, "n_files")), T.cell(ok2, T.get(s2, "n_skipped_dirs"))))
    lines.append("S3 代码文件 {} 个，内容不同的 {} 个".format(
        T.cell(ok3, T.get(s3, "n_code")), T.cell(ok3, T.get(s3, "n_distinct_code"))))
    for tree in TREES:
        p = T.get(s3, "by_tree_proposed", tree, default={}) or {}
        a = T.get(s3, "by_tree_area", tree, default={}) or {}
        lines.append("S3 {}：主区 {}，工作区 {}；建议 migrate {}，review {}，archive {}，discard {}".format(
            tree, T.cell(ok3, a.get("main", 0)), T.cell(ok3, a.get("scratch", 0)), T.cell(ok3, p.get("migrate", 0)),
            T.cell(ok3, p.get("review", 0)), T.cell(ok3, p.get("archive", 0)), T.cell(ok3, p.get("discard", 0))))
    lp = T.get(s3, "lines_by_proposed", default={}) or {}
    lines.append("S3 行数：migrate {}，review {}，archive {}，discard {}".format(
        T.cell(ok3, lp.get("migrate", 0)), T.cell(ok3, lp.get("review", 0)), T.cell(ok3, lp.get("archive", 0)),
        T.cell(ok3, lp.get("discard", 0))))
    bk = T.get(s3, "data", "bytes_by_kind", default={}) or {}
    lines.append("S3 数据类文件：{} 组，共 {} GB（raw {}，sim {}，derived {}，artifact {}，result {}）；其中别处也有一份的 {} GB".format(
        T.cell(ok3, T.get(s3, "data", "n_groups")),
        T.cell(ok3, T.get(s3, "data", "bytes", default=0) / 1e9 if ok3 else None, "{:.2f}"),
        *[T.cell(ok3, bk.get(k, 0) / 1e9 if ok3 else None, "{:.2f}") for k in ("raw", "sim", "derived", "artifact", "result")],
        T.cell(ok3, T.get(s3, "data", "bytes_also_elsewhere", default=0) / 1e9 if ok3 else None, "{:.2f}")))
    return lines


def run_s4():
    s1, s2, s3 = (T.load_json(p) if os.path.exists(p) else None for p in (P_S1, P_S2, P_S3))
    lines = block_lines(s1, s2, s3)
    lines.append("墙钟 S2 {} s，S3 {} s；index 下：{}".format(
        T.cell(s2 is not None, T.get(s2, "wall_s"), "{:.0f}"), T.cell(s3 is not None, T.get(s3, "wall_s"), "{:.0f}"),
        ", ".join(sorted(n for n in os.listdir(P_INDEX) if n.endswith(".csv")))))
    print(TASK.write_block(lines))
    return {"json": TASK.block_path, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "两项 sha256 相符；本脚本规则检查无错误无警告；分类的已知答案相符；四个旧文件夹与 index 目录都在；名为 nul 的文件读得到；all_pass 为真",
    "S2": "index\\FILE_INVENTORY.csv 写出",
    "S3": "index\\CODE_INDEX.csv 与 index\\DATA_CANDIDATES.csv 写出",
    "S4": "RF1-r_CLOSING_BLOCK.txt 写出，14 行",
}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, {"S1": run_s1, "S2": run_s2, "S3": run_s3, "S4": run_s4}, EXPECT))
