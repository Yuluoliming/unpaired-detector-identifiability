# -*- coding: utf-8 -*-
"""otus_analysis.codemap -- a map of every .py file in the repository, the three old projects' code included.

Does: walks the new tree (src, probes, studies, task_book, paper, figures, tests, index, scripts, configs) and the old
trees, hashes each .py after CRLF -> LF, parses it, groups byte-identical files, finds duplicated functions, and gives
each file a status and a kind by the rules below.  Since M4 (2026-12-08) the old projects otus, dimuon_anchor and
otus_fastsim are split by type into <folder>/<project> subtrees (scripts/otus, probes/otus_fastsim, docs/dimuon_anchor,
archive/otus ...); those subtrees, src/otus, src/dimuon_anchor_release and _audit are the old trees (OLD_TREES).  The
installed toolkit src/otus_fastsim and its tests tests/otus_fastsim are current code.
Reads: .py files only (never .git, .venv, site-packages, node_modules, __pycache__; never files over 3 MB), and
index/CODE_INDEX.csv when present (RF1's proposal per old file).  Writes: only through write().

    rows, groups, func_dups, summary = ...   all four come out of build(root)
    build(root)                  -> {"rows", "groups", "function_duplicates", "summary"}   (no files written)
    write(root, index_dir)       -> the same dict, after writing CODE_MAP.csv, DUPLICATES.csv,
                                    FUNCTION_DUPLICATES.csv and CODE_MAP_SUMMARY.json into index_dir

RULES (a small table each; change the table, not the code)

status, first rule that fits wins:
    test      the file is under tests/
    src       the file is under src/ (the library)
    scratch   a folder of the path matches SCRATCH_SEGMENT (tmp*, temp*, logs, debug*, scratch*, smoke*), or the
              file name matches SCRATCH_STEM (a smoke or debug script)
    frozen    task_book/<anything>_payload/ and studies/: inputs or records of formal runs, loaded by sha256
    copy      byte-identical to the canonical member of its group, and not the canonical member itself
    evidence  everything else (probes, old-folder scripts, paper, figures, index, other task_book files)
A frozen or scratch file that is also a copy keeps its status; its copy_group and canonical columns say where the
original is.  "canonical" of a group is the member with the lowest CANON_ORDER rank, ties broken by the shortest
path and then alphabetically; scratch paths rank last.

kind, first rule that fits wins:
    test      under tests/, or the file name starts with test_
    library   some other file imports a module with this file's name (the folder name for __init__.py), or loads
              a path ending in this file's name
    plot      imports matplotlib and calls savefig
    driver    has an if __name__ == "__main__" block, or imports argparse
    other     anything else (also files that do not parse)

RF1 agreement (old-folder rows with an RF1 proposal): copy <-> discard and evidence/scratch/frozen <-> archive
count as agreement; RF1's migrate and review have no counterpart in status and give "open".
"""
import ast
import collections
import csv
import hashlib
import json
import os
import re
import warnings

NEW_TREES = ("src", "probes", "studies", "task_book", "paper", "figures", "tests", "index", "scripts", "configs")
OLD_PROJECTS = ("otus", "dimuon_anchor", "otus_fastsim")
OLD_TREES = tuple("%s/%s" % (top, proj) for top in ("scripts", "probes", "studies", "paper", "figures", "configs",
                                                     "docs", "archive", "tests") for proj in OLD_PROJECTS
                  if (top, proj) != ("tests", "otus_fastsim")) + ("src/otus", "src/dimuon_anchor_release", "_audit")
ALL_TREES = NEW_TREES + OLD_TREES


def tree_of(path):
    """The longest entry of ALL_TREES that is the path or a prefix of it (followed by "/"); else the first segment."""
    best = ""
    for t in ALL_TREES:
        if (path == t or path.startswith(t + "/")) and len(t) > len(best):
            best = t
    return best or path.split("/")[0]


def _is_reparse(path):
    try:
        return bool(getattr(os.lstat(path), "st_file_attributes", 0) & 0x400)
    except OSError:
        return False

PRUNE_DIRS = frozenset({".git", ".venv", "venv", "site-packages", "node_modules", "__pycache__",
                        ".ipynb_checkpoints"})
MAX_BYTES = 3 * 1024 * 1024
MIN_FUNCTION_LINES = 5          # a function is compared with others from this many lines on
FUNCTION_DUP_LIMIT = 2000

# status rules --------------------------------------------------------------------------------------------
SCRATCH_SEGMENT = re.compile(r"^(tmp.*|temp.*|_tmp.*|logs?|debug.*|_?scratch.*|smoke.*)$", re.IGNORECASE)
SCRATCH_STEM = re.compile(r"(^|_)(smoke|debug)(_|$)", re.IGNORECASE)
FROZEN_TREES = ("studies",)
FROZEN_PAYLOAD = re.compile(r"_payload$")            # a folder of task_book

# canonical member of a copy group: lowest rank wins ------------------------------------------------------
CANON_ORDER = (("src", 0), ("task_book", 1), ("studies", 2), ("probes", 3), ("scripts", 4))
OLD_DEFAULT_RANK = 5            # other paths of the old folders, unless under an excluded folder
EXCLUDED_OLD_SEGMENT = re.compile(r"^(tmp.*|temp.*|.*backup.*|logs?)$", re.IGNORECASE)
OTHER_RANK = 6                  # anything else, and old-folder paths under an excluded folder
SCRATCH_RANK = 7                # scratch paths come last

# how an old folder is named inside a path or an import ---------------------------------------------------
OLD_TOKEN = {name: re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")
             for name in OLD_PROJECTS + ("_audit",)}

ROW_COLUMNS = ("tree", "path", "area", "lines", "sha256_lf", "parse_ok", "copy_group", "canonical", "status",
               "kind", "imports_old", "rf1_proposed", "agree")
GROUP_COLUMNS = ("group", "n_files", "lines_each", "canonical", "others", "trees")
FUNCTION_COLUMNS = ("function", "n_copies", "lines", "extra_lines", "files")

RF1_STATUS_PAIR = {"copy": "discard", "evidence": "archive", "scratch": "archive", "frozen": "archive"}


# --- reading ----------------------------------------------------------------------------------------------
def _rel(root, path):
    return os.path.relpath(path, root).replace("\\", "/")


def list_py_files(root, trees=ALL_TREES):
    """Relative paths (forward slashes) of every .py under the listed trees, sorted."""
    found = []
    trees = [t for t in trees if not any(t.startswith(a + "/") for a in trees)]     # walked as part of a listed tree
    for tree in trees:
        top = os.path.join(root, tree)
        if not os.path.isdir(top):
            continue
        for dirpath, dirnames, filenames in os.walk(top, onerror=None):
            dirnames[:] = [d for d in dirnames if d not in PRUNE_DIRS
                           and not _is_reparse(os.path.join(dirpath, d))]
            for name in filenames:
                if name.endswith(".py"):
                    found.append(_rel(root, os.path.join(dirpath, name)))
    return sorted(set(found))


def normalise(raw):
    """CRLF -> LF.  The hash and the line count are taken on this form."""
    return raw.replace(b"\r\n", b"\n")


def count_lines(text):
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def _call_name(node):
    f = node.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _is_main_guard(node):
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    left = node.test.left
    return isinstance(left, ast.Name) and left.id == "__name__"


def _syspath_text(node):
    f = node.func
    if (isinstance(f, ast.Attribute) and f.attr in ("insert", "append") and isinstance(f.value, ast.Attribute)
            and f.value.attr == "path" and node.args):
        try:
            return ast.unparse(node.args[-1])
        except (ValueError, RecursionError):
            return "?"
    return None


def _function_record(node):
    """(id, name, lines) of a function of MIN_FUNCTION_LINES lines or more, else None."""
    n = (node.end_lineno or node.lineno) - node.lineno + 1
    if n < MIN_FUNCTION_LINES:
        return None
    body = ast.dump(ast.Module(body=node.body, type_ignores=[]), annotate_fields=False, include_attributes=False)
    return (hashlib.sha1((node.name + "|" + body).encode("utf-8", "replace")).hexdigest(), node.name, n)


def inspect_source(text):
    """Facts out of one source text: parse_ok, imported names, sys.path texts, strings ending .py, main/argparse/
    matplotlib/savefig flags, the duplicated-function candidates."""
    facts = {"parse_ok": True, "names": set(), "syspath": [], "py_strings": [], "main": False,
             "argparse": False, "matplotlib": False, "savefig": False, "funcs": []}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        facts["parse_ok"] = False
        return facts
    for node in tree.body:
        if _is_main_guard(node):
            facts["main"] = True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                facts["names"].update(a.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                facts["names"].update(node.module.split("."))
            facts["names"].update(a.name for a in node.names)
        elif isinstance(node, ast.Call):
            sp = _syspath_text(node)
            if sp is not None:
                facts["syspath"].append(sp)
            if _call_name(node) == "savefig":
                facts["savefig"] = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith(".py"):
            facts["py_strings"].append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rec = _function_record(node)
            if rec is not None:
                facts["funcs"].append(rec)
    facts["argparse"] = "argparse" in facts["names"]
    facts["matplotlib"] = "matplotlib" in facts["names"]
    return facts


def scan(root, trees=ALL_TREES):
    """{relative path: record} for every readable .py.  Unreadable or oversized files are left out and counted
    under the key "" -> {"skipped": n}."""
    records = {}
    skipped = 0
    for rel in list_py_files(root, trees):
        full = os.path.join(root, rel.replace("/", os.sep))
        try:
            if os.path.getsize(full) > MAX_BYTES:
                skipped += 1
                continue
            with open(full, "rb") as handle:
                raw = handle.read()
        except OSError:
            skipped += 1
            continue
        norm = normalise(raw)
        text = norm.decode("utf-8-sig", "replace")      # a byte-order mark is not code
        rec = inspect_source(text)
        rec.update({"path": rel, "tree": tree_of(rel), "lines": count_lines(text),
                    "sha": hashlib.sha256(norm).hexdigest()})
        records[rel] = rec
    records[""] = {"skipped": skipped}
    return records


# --- rules ------------------------------------------------------------------------------------------------
def segments(path):
    return path.split("/")


def is_scratch(path):
    parts = segments(path)
    if any(SCRATCH_SEGMENT.match(p) for p in parts[1:-1]):
        return True
    return bool(SCRATCH_STEM.search(os.path.splitext(parts[-1])[0]))


def is_frozen(path):
    parts = segments(path)
    if tree_of(path) in FROZEN_TREES:          # not studies/<project>: the old projects' run products (M4)
        return True
    return parts[0] == "task_book" and any(FROZEN_PAYLOAD.search(p) for p in parts[1:-1])


def canonical_rank(path):
    """Lower is preferred as the canonical member of a copy group (table CANON_ORDER)."""
    if is_scratch(path):
        return SCRATCH_RANK
    parts = segments(path)
    if tree_of(path) in OLD_TREES:             # first: since M4 the old trees sit inside src/, scripts/, probes/ ...
        if any(EXCLUDED_OLD_SEGMENT.match(p) for p in parts[1:-1]):
            return OTHER_RANK
        return OLD_DEFAULT_RANK
    for prefix, rank in CANON_ORDER:
        if path == prefix or path.startswith(prefix + "/"):
            return rank
    return OTHER_RANK


def canonical_of(paths):
    return min(paths, key=lambda p: (canonical_rank(p), len(p), p))


def status_of(path, canonical):
    """canonical: the group's canonical path, or "" when the file has no copy."""
    top = path.split("/")[0]
    if top == "tests":
        return "test"
    if top == "src":
        return "src"
    if is_scratch(path):
        return "scratch"
    if is_frozen(path):
        return "frozen"
    if canonical and canonical != path:
        return "copy"
    return "evidence"


def area_of(path):
    rest = path[len(tree_of(path)):].lstrip("/").split("/")
    return rest[0] if len(rest) > 1 else ""


def _stem(path):
    parts = segments(path)
    stem = os.path.splitext(parts[-1])[0]
    if stem == "__init__" and len(parts) > 1:
        return parts[-2]
    return stem


def imported_by(records):
    """{module name: set of importing paths}: names of imports, plus the stems of strings that end in .py."""
    users = collections.defaultdict(set)
    for path, rec in records.items():
        if not path:
            continue
        for name in rec["names"]:
            users[name].add(path)
        for s in rec["py_strings"]:
            users[os.path.splitext(os.path.basename(s.replace("\\", "/")))[0]].add(path)
    return users


def kind_of(path, rec, users):
    parts = segments(path)
    if parts[0] == "tests" or parts[-1].startswith("test_"):
        return "test"
    if users.get(_stem(path), set()) - {path}:
        return "library"
    if rec["matplotlib"] and rec["savefig"]:
        return "plot"
    if rec["main"] or rec["argparse"]:
        return "driver"
    return "other"


def _own_name(path):
    """The old project a file belongs to: <folder>/<project>/... (src/dimuon_anchor_release is dimuon_anchor's), else
    the last segment of its tree."""
    parts = segments(path)
    if len(parts) > 2 and parts[1] in OLD_PROJECTS + ("dimuon_anchor_release",):
        return "dimuon_anchor" if parts[1] == "dimuon_anchor_release" else parts[1]
    return tree_of(path).split("/")[-1]


def old_folders_reached(path, rec):
    """Old folders (other than the file's own) named in its sys.path inserts, its imports or its .py strings."""
    own = _own_name(path)
    texts = list(rec["syspath"]) + list(rec["py_strings"]) + sorted(rec["names"])
    reached = set()
    for name, token in OLD_TOKEN.items():
        if name != own and any(token.search(t) for t in texts):
            reached.add(name)
    return ";".join(sorted(reached))


def _m4_moves(index_dir):
    """{old: new} of the units M4 moved (index/M4_MOVE_MAP.csv beside CODE_INDEX.csv); {} when it is missing"""
    p = os.path.join(index_dir, "M4_MOVE_MAP.csv")
    moves = {}
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["kind"].startswith("unit_") and row["old"].startswith("legacy/"):
                    moves[row["old"]] = row["new"]
    return moves


def _m4_place(key, moves):
    """where the file named key (legacy/<project>/...) is since M4: its unit's new place plus the rest"""
    k = key
    while k:
        if k in moves:
            return moves[k] + key[len(k):]
        if "/" not in k:
            break
        k = k.rsplit("/", 1)[0]
    return key


def load_rf1(path):
    """{path: proposed} from RF1's CODE_INDEX.csv; {} when the file is missing.  RF1 named the old files by their
    pre-M3 paths (otus/..., otus_fastsim/...); they are taken through legacy/ and the M4 move map to where they are."""
    if not os.path.isfile(path):
        return {}
    out = {}
    moves = _m4_moves(os.path.dirname(path))
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row.get("path", "").replace("\\", "/")
            if key.startswith(("otus/", "dimuon_anchor/", "otus_fastsim/")):
                key = _m4_place("legacy/" + key, moves)
            out[key] = row.get("proposed", "")
    return out


def agreement(status, rf1, is_noncanonical_copy=False):
    """A scratch or frozen file that is a non-canonical copy counts as a copy here (RF1 discards copies)."""
    if not rf1:
        return ""
    if is_noncanonical_copy and status in ("scratch", "frozen"):
        status = "copy"
    if rf1 in ("migrate", "review"):
        return "open"
    return "yes" if RF1_STATUS_PAIR.get(status) == rf1 else "no"


# --- assembling -------------------------------------------------------------------------------------------
def copy_groups(records):
    """[[paths...]] of byte-identical files, biggest total lines first; each list sorted canonical-first."""
    by_hash = collections.defaultdict(list)
    for path, rec in records.items():
        if path:
            by_hash[rec["sha"]].append(path)
    groups = []
    for paths in by_hash.values():
        if len(paths) > 1:
            canon = canonical_of(paths)
            groups.append([canon] + sorted(p for p in paths if p != canon))
    groups.sort(key=lambda g: (-(len(g) - 1) * records[g[0]]["lines"], g[0]))
    return groups


def make_rows(records, groups, rf1):
    users = imported_by(records)
    group_of = {}
    for i, members in enumerate(groups, 1):
        for p in members:
            group_of[p] = ("G{:05d}".format(i), members[0])
    rows = []
    for path in sorted(p for p in records if p):
        rec = records[path]
        gid, canon = group_of.get(path, ("", ""))
        status = status_of(path, canon)
        old = rec["tree"] in OLD_TREES
        proposed = rf1.get(path, "") if old else ""
        rows.append({"tree": rec["tree"], "path": path, "area": area_of(path), "lines": rec["lines"],
                     "sha256_lf": rec["sha"], "parse_ok": rec["parse_ok"], "copy_group": gid,
                     "canonical": canon, "status": status, "kind": kind_of(path, rec, users),
                     "imports_old": old_folders_reached(path, rec), "rf1_proposed": proposed,
                     "agree": agreement(status, proposed, bool(canon) and canon != path) if old else ""})
    return rows


def make_group_rows(records, groups):
    out = []
    for i, members in enumerate(groups, 1):
        out.append({"group": "G{:05d}".format(i), "n_files": len(members), "lines_each": records[members[0]]["lines"],
                    "canonical": members[0], "others": ";".join(members[1:]),
                    "trees": ";".join(sorted({tree_of(p) for p in members}))})
    return out


def function_duplicates(records, limit=FUNCTION_DUP_LIMIT):
    """Functions (name + body, from MIN_FUNCTION_LINES lines) that occur in files of different content.
    Files that are exact copies of one another count once (the copy groups are listed apart).  Sorted by
    lines x (copies - 1).  Returns (rows[:limit], raw_group_count, group_count_by_content); the raw count treats
    every file alone."""
    seen = collections.defaultdict(list)       # id -> [(path, name, lines)]
    for path, rec in records.items():
        if path:
            for fid, name, n in rec["funcs"]:
                seen[fid].append((path, name, n))
    raw = sum(1 for v in seen.values() if len({p for p, _, _ in v}) > 1)
    rows = []
    for v in seen.values():
        one_per_content = {}
        for p, name, n in v:
            one_per_content.setdefault(records[p]["sha"], []).append((p, name, n))
        if len(one_per_content) < 2:
            continue
        occurrences = sum(len(x) for x in one_per_content.values())
        paths = sorted({canonical_of([p for p, _, _ in x]) for x in one_per_content.values()})
        rows.append({"function": v[0][1], "n_copies": occurrences, "lines": v[0][2],
                     "extra_lines": v[0][2] * (occurrences - 1), "files": ";".join(paths)})
    rows.sort(key=lambda r: (-r["extra_lines"], r["function"], r["files"]))
    return rows[:limit], raw, len(rows)


def _bucket(rows, key):
    out = {}
    for k in sorted({key(r) for r in rows}):
        sub = [r for r in rows if key(r) == k]
        distinct = {}
        for r in sub:
            distinct.setdefault(r["sha256_lf"], r["lines"])
        out[k] = {"files": len(sub), "lines": sum(r["lines"] for r in sub),
                  "distinct_files": len(distinct), "distinct_lines": sum(distinct.values())}
    return out


def _disagreement_reason(row):
    if row["status"] == "copy" or (row["copy_group"] and row["canonical"] != row["path"]):
        return "copy_of_new_tree_file" if tree_of(row["canonical"]) not in OLD_TREES else "copy_within_old_folders"
    if row["rf1_proposed"] == "discard":
        return "rf1_discard_but_canonical_here" if row["copy_group"] else "rf1_discard_but_unique_here"
    return "other"


def summarise(rows, groups, records, func_raw, func_rows, func_total):
    cross = [g for g in groups if len({tree_of(p) for p in g}) > 1]
    pairs = collections.Counter(tuple(sorted({tree_of(p) for p in g})) for g in cross)
    probe_old = [g for g in cross if any(tree_of(p) in OLD_TREES for p in g)
                 and any(tree_of(p) not in OLD_TREES for p in g)]
    old_rows = [r for r in rows if r["tree"] in OLD_TREES and r["rf1_proposed"]]
    crosstab = collections.Counter((r["status"], r["rf1_proposed"]) for r in old_rows)
    reasons = collections.Counter()
    examples = collections.defaultdict(list)
    for r in old_rows:
        if r["agree"] == "no":
            why = _disagreement_reason(r)
            reasons[why] += 1
            if len(examples[why]) < 5:
                examples[why].append(r["path"])
    extra_lines = sum((len(g) - 1) * records[g[0]]["lines"] for g in groups)
    return {
        "files": len(rows), "lines": sum(r["lines"] for r in rows), "skipped_files": records[""]["skipped"],
        "unparsable": sum(1 for r in rows if not r["parse_ok"]),
        "per_tree": _bucket(rows, lambda r: r["tree"]),
        "per_status": _bucket(rows, lambda r: r["status"]),
        "per_kind": _bucket(rows, lambda r: r["kind"]),
        "per_tree_status": _bucket(rows, lambda r: r["tree"] + "/" + r["status"]),
        "copies": {"groups": len(groups), "extra_files": sum(len(g) - 1 for g in groups),
                   "extra_lines": extra_lines, "distinct_files": len({r["sha256_lf"] for r in rows}),
                   "frozen_files_in_copy_groups": sum(1 for r in rows if r["status"] == "frozen" and r["copy_group"]),
                   "largest_groups": [{"group": "G{:05d}".format(i), "n_files": len(g), "lines_each": records[g[0]]["lines"],
                                       "canonical": g[0]} for i, g in enumerate(groups[:20], 1)]},
        "cross_tree_copy_groups": {"count": len(cross),
                                   "by_trees": {"+".join(k): v for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])},
                                   "new_tree_holds_old_folder_copy": len(probe_old),
                                   "examples": [g[:4] for g in probe_old[:10]]},
        "rf1": {"rows_compared": len(old_rows), "old_rows_without_proposal": sum(
            1 for r in rows if r["tree"] in OLD_TREES and not r["rf1_proposed"]),
                "agree": dict(collections.Counter(r["agree"] for r in old_rows)),
                "status_by_rf1_proposed": {"{}|{}".format(s, p): n for (s, p), n in sorted(crosstab.items())},
                "disagreement_reasons": dict(reasons), "disagreement_examples": dict(examples)},
        "functions": {"duplicated_groups_by_content": func_total,
                      "listed": len(func_rows), "groups_counting_every_file": func_raw,
                      "extra_lines_listed": sum(r["extra_lines"] for r in func_rows)},
    }


def build(root, rf1_path=None, trees=ALL_TREES):
    """Scan root and return {"rows", "groups", "function_duplicates", "summary"}; nothing is written."""
    if rf1_path is None:
        rf1_path = os.path.join(root, "index", "CODE_INDEX.csv")
    records = scan(root, trees)
    groups = copy_groups(records)
    rf1 = load_rf1(rf1_path)
    rows = make_rows(records, groups, rf1)
    func_rows, func_raw, func_total = function_duplicates(records)
    summary = summarise(rows, groups, records, func_raw, func_rows, func_total)
    return {"rows": rows, "groups": make_group_rows(records, groups), "function_duplicates": func_rows,
            "summary": summary}


def _write_csv(path, columns, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r[c] for c in columns})


def write(root, index_dir, rf1_path=None):
    """build(root), then write the four files into index_dir.  Returns the build result."""
    result = build(root, rf1_path)
    os.makedirs(index_dir, exist_ok=True)
    _write_csv(os.path.join(index_dir, "CODE_MAP.csv"), ROW_COLUMNS, result["rows"])
    _write_csv(os.path.join(index_dir, "DUPLICATES.csv"), GROUP_COLUMNS, result["groups"])
    _write_csv(os.path.join(index_dir, "FUNCTION_DUPLICATES.csv"), FUNCTION_COLUMNS, result["function_duplicates"])
    with open(os.path.join(index_dir, "CODE_MAP_SUMMARY.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result["summary"], handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    return result
