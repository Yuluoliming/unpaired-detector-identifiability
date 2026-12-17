# -*- coding: utf-8 -*-
"""Checks of otus_analysis.codemap on a small temporary tree (independent of the real project)."""
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from otus_analysis import codemap  # noqa: E402

BODY = (
    "def f(x):\n"
    "    y = x + 1\n"
    "    z = y * 2\n"
    "    w = z - 3\n"
    "    return w\n"
)


def _put(root, rel, text, crlf=False):
    full = os.path.join(str(root), *rel.split("/"))
    os.makedirs(os.path.dirname(full), exist_ok=True)
    data = text.replace("\n", "\r\n") if crlf else text
    with open(full, "wb") as handle:
        handle.write(data.encode("utf-8"))


def _row(result, path):
    return [r for r in result["rows"] if r["path"] == path][0]


def test_copies_and_canonical_order(tmp_path):
    _put(tmp_path, "scripts/otus/a/tool.py", BODY)
    _put(tmp_path, "probes/p1/tool.py", BODY)
    _put(tmp_path, "src/otus_analysis/tool.py", BODY)
    _put(tmp_path, "scripts/otus/tmp/tool.py", BODY)
    res = codemap.build(str(tmp_path))
    assert len(res["groups"]) == 1
    g = res["groups"][0]
    assert g["canonical"] == "src/otus_analysis/tool.py" and g["n_files"] == 4
    assert _row(res, "probes/p1/tool.py")["status"] == "copy"
    assert _row(res, "scripts/otus/a/tool.py")["status"] == "copy"
    assert _row(res, "src/otus_analysis/tool.py")["status"] == "src"
    assert _row(res, "scripts/otus/tmp/tool.py")["status"] == "scratch"


def test_canonical_preference_without_src(tmp_path):
    for rel in ("scripts/otus/z.py", "scripts/dimuon_anchor/z.py", "scripts/otus_fastsim/z.py", "probes/q/z.py", "scripts/otus/backup/z.py"):
        _put(tmp_path, rel, BODY)
    assert codemap.build(str(tmp_path))["groups"][0]["canonical"] == "probes/q/z.py"
    assert codemap.canonical_of(["scripts/otus/z.py", "src/otus_fastsim/z.py", "scripts/otus/backup/z.py"]) == "src/otus_fastsim/z.py"
    assert codemap.canonical_of(["scripts/otus/b.py", "scripts/dimuon_anchor/b.py"]) == "scripts/otus/b.py"       # shorter path wins
    assert codemap.canonical_of(["scripts/otus/release_backup/b.py", "scripts/otus/zz/b.py"]) == "scripts/otus/zz/b.py"


def test_crlf_is_normalised(tmp_path):
    _put(tmp_path, "probes/a/m.py", BODY, crlf=True)
    _put(tmp_path, "scripts/otus/m.py", BODY, crlf=False)
    res = codemap.build(str(tmp_path))
    a, b = _row(res, "probes/a/m.py"), _row(res, "scripts/otus/m.py")
    assert a["sha256_lf"] == b["sha256_lf"] and a["lines"] == b["lines"] == 5
    assert a["copy_group"] == b["copy_group"] != ""


def test_scratch_and_frozen_rules(tmp_path):
    _put(tmp_path, "scripts/otus/tmp_x/a.py", "x = 1\n")
    _put(tmp_path, "scripts/otus/logs/b.py", "x = 2\n")
    _put(tmp_path, "probes/p/run_smoke.py", "x = 3\n")
    _put(tmp_path, "probes/p/real.py", "x = 4\n")
    _put(tmp_path, "task_book/G3_payload/g3.py", "x = 5\n")
    _put(tmp_path, "task_book/notes/n.py", "x = 6\n")
    _put(tmp_path, "studies/S1/s.py", "x = 7\n")
    _put(tmp_path, "studies/otus/r/c.py", "x = 8\n")
    _put(tmp_path, "tests/test_a.py", "def test_a():\n    assert True\n")
    res = codemap.build(str(tmp_path))
    status = {r["path"]: r["status"] for r in res["rows"]}
    assert status["scripts/otus/tmp_x/a.py"] == "scratch" and status["scripts/otus/logs/b.py"] == "scratch"
    assert status["probes/p/run_smoke.py"] == "scratch" and status["probes/p/real.py"] == "evidence"
    assert status["task_book/G3_payload/g3.py"] == "frozen" and status["task_book/notes/n.py"] == "evidence"
    assert status["studies/S1/s.py"] == "frozen" and status["tests/test_a.py"] == "test"
    assert status["studies/otus/r/c.py"] == "evidence"


def test_kind_imports_old_and_rf1(tmp_path):
    _put(tmp_path, "probes/p/lib.py", "def g():\n    return 1\n")
    _put(tmp_path, "probes/p/drv.py",
         "import sys, os\nsys.path.insert(0, os.path.join('r', 'otus_fastsim', 'repo'))\nimport lib\n"
         "if __name__ == '__main__':\n    lib.g()\n")
    _put(tmp_path, "probes/p/pl.py", "import matplotlib.pyplot as plt\nplt.savefig('a.png')\n")
    _put(tmp_path, "scripts/otus/o.py", BODY)
    _put(tmp_path, "scripts/otus/o2.py", BODY)
    _put(tmp_path, "index/CODE_INDEX.csv", "tree,path,proposed\notus,otus/o.py,archive\notus,otus/o2.py,discard\n")
    _put(tmp_path, "index/M4_MOVE_MAP.csv", "kind,old,new,type,files,bytes,sha256_before,sha256_after,note\n"
         "unit_move,legacy/otus/o.py,scripts/otus/o.py,code,1,0,,,\nunit_move,legacy/otus/o2.py,scripts/otus/o2.py,code,1,0,,,\n")
    res = codemap.build(str(tmp_path))
    assert _row(res, "probes/p/lib.py")["kind"] == "library"
    assert _row(res, "probes/p/drv.py")["kind"] == "driver"
    assert _row(res, "probes/p/drv.py")["imports_old"] == "otus_fastsim"
    assert _row(res, "probes/p/pl.py")["kind"] == "plot"
    assert _row(res, "scripts/otus/o.py")["status"] == "evidence" and _row(res, "scripts/otus/o.py")["agree"] == "yes"
    assert _row(res, "scripts/otus/o2.py")["status"] == "copy" and _row(res, "scripts/otus/o2.py")["agree"] == "yes"


def test_function_duplicates_count_content_once(tmp_path):
    _put(tmp_path, "scripts/otus/a.py", BODY + "A = 1\n")
    _put(tmp_path, "probes/b.py", BODY + "B = 2\n")
    _put(tmp_path, "probes/b_copy.py", BODY + "B = 2\n")
    res = codemap.build(str(tmp_path))
    fd = res["function_duplicates"]
    assert len(fd) == 1 and fd[0]["function"] == "f" and fd[0]["n_copies"] == 3
    assert fd[0]["lines"] == 5 and fd[0]["files"].count(";") == 1


def test_write_creates_files(tmp_path):
    _put(tmp_path, "probes/a.py", BODY)
    _put(tmp_path, "scripts/otus/a.py", BODY)
    out = os.path.join(str(tmp_path), "index")
    res = codemap.write(str(tmp_path), out)
    for name in ("CODE_MAP.csv", "DUPLICATES.csv", "FUNCTION_DUPLICATES.csv", "CODE_MAP_SUMMARY.json"):
        assert os.path.isfile(os.path.join(out, name))
    assert res["summary"]["copies"]["groups"] == 1


def test_junction_is_not_followed(tmp_path):
    if os.name != "nt":
        pytest.skip("directory junctions are a Windows feature")
    _put(tmp_path, "scripts/otus/real/a.py", BODY)
    link = os.path.join(str(tmp_path), "scripts", "otus", "link")
    target = os.path.join(str(tmp_path), "scripts", "otus", "real")
    subprocess.run(["cmd", "/c", "mklink", "/J", link, target], check=True, capture_output=True)
    found = codemap.list_py_files(str(tmp_path))
    assert found.count("scripts/otus/real/a.py") == 1
    assert not [f for f in found if f.startswith("scripts/otus/link")]
