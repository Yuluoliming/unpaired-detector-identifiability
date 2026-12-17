# -*- coding: utf-8 -*-
"""DOC1 driver -- three corrections to the plan document, as decided by Ziqing on 2026-11-20.

Run only as: "<PY>" -B "<OUT>\\doc1.py" --step <S1 | apply | S5>
S1 checks the document against the sha256 fixed in advance, keeps a copy of the original in the output
directory and proves on that copy that the three replacements give the text fixed in advance.
apply writes the document.  Nothing else is changed.
"""
import hashlib
import os
import sys

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

TASK = T.Task("DOC1", P_HERE, [os.path.abspath(__file__)])
P_DOC = os.path.join(ROOT, "docs", "OTUS_PROGRAM_PLAN_v2.0_2026-11-10.md")
P_KEEP = TASK.path("original_OTUS_PROGRAM_PLAN_v2.0_2026-11-10.md")
P_S1 = TASK.path("S1_checks.json")
P_S2 = TASK.path("S2_applied.json")

SHA_BEFORE = "504805ded9a5b56ec060cfb0647757f6cac8ac44da4569190d66e2372ec18236"
SHA_AFTER = "a8618e3e01fb8289f5a192b5fcc6f2a88cfde459adcb651db27f97211e05b01b"
NO_DATE = "不设（2026-11-19 决定不设时间节点）"
# (old text, new text): each old text must occur exactly once
REPLACEMENTS = (
    ("核已交付（B0e）；修正层未建；地基验证未做",
     "核已交付（B0e）；修正层已写成模块并装入（`b0s_correction`，FND6a），核世界里的注入测试见 `_audit\\FND6b`、"
     "`FND6b-r`、`FND6c`；全模拟世界的注入测试未做；地基验证未做（2026-11-21 更正：原文是“修正层未建”）"),
    ("| **G3：**注入测试通过预注册判据 | 2027-01-25 | 未开始 |",
     "| **G3：**注入测试通过预注册判据 | " + NO_DATE + " | 未开始 |"),
    ("| **G4：**留出共振落在不确定度内 | 2027-02-26 | 未开始 |",
     "| **G4：**留出共振落在不确定度内 | " + NO_DATE + " | 未开始 |"),
)


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_text(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def corrected(text):
    """The text with the replacements applied; raises unless each old text occurs exactly once."""
    for old, new in REPLACEMENTS:
        n = text.count(old)
        if n != 1:
            raise RuntimeError("expected one occurrence, found {}: {}".format(n, old))
        text = text.replace(old, new)
    return text


def changed_lines(a, b):
    la, lb = a.split("\n"), b.split("\n")
    if len(la) != len(lb):
        raise RuntimeError("the number of lines changed: {} -> {}".format(len(la), len(lb)))
    return [i + 1 for i, (x, y) in enumerate(zip(la, lb)) if x != y]


def run_s1():
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes()}
    toy = "a\n" + "\n".join(old for old, _ in REPLACEMENTS) + "\nz\n"
    k1 = {"changed": changed_lines(toy, corrected(toy))}
    k1["pass"] = bool(k1["changed"] == [2, 3, 4])
    try:
        corrected("a\nz\n")
        k2 = {"pass": False}
    except RuntimeError as exc:
        k2 = {"pass": True, "message": str(exc)[:60]}
    text = read_text(P_DOC)
    k3 = {"sha256": sha_text(text), "file_sha256": T.sha256_file(P_DOC), "want": SHA_BEFORE}
    k3["pass"] = bool(k3["sha256"] == SHA_BEFORE and k3["file_sha256"] == SHA_BEFORE)
    if not k3["pass"]:
        out.update({"K1": k1, "K2": k2, "K3": k3, "all_pass": False})
        T.write_json(P_S1, out)
        raise RuntimeError("S1: the document is not the one fixed in advance")
    write_text(P_KEEP, text)
    new = corrected(read_text(P_KEEP))
    k4 = {"sha256": sha_text(new), "want": SHA_AFTER, "changed": changed_lines(text, new)}
    k4["pass"] = bool(k4["sha256"] == SHA_AFTER and k4["changed"] == [48, 121, 122])
    k5 = {"kept_sha256": T.sha256_file(P_KEEP), "pass": bool(T.sha256_file(P_KEEP) == SHA_BEFORE)}
    out.update({"K1": k1, "K2": k2, "K3": k3, "K4": k4, "K5": k5})
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    T.write_json(P_S1, out)
    if not out["all_pass"]:
        raise RuntimeError("S1: {}".format(out["criteria"]))
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_apply():
    TASK.freeze_check(P_S1)
    text = read_text(P_DOC)
    if sha_text(text) != SHA_BEFORE:
        raise RuntimeError("apply: the document changed since S1")
    new = corrected(text)
    if sha_text(new) != SHA_AFTER:
        raise RuntimeError("apply: the corrected text is not the one fixed in advance")
    write_text(P_DOC, new)
    back = read_text(P_DOC)
    out = {"step": "apply", "before": SHA_BEFORE, "after": T.sha256_file(P_DOC), "want_after": SHA_AFTER,
           "changed_lines": changed_lines(text, back),
           "new_lines": {str(i): back.split("\n")[i - 1] for i in changed_lines(text, back)}}
    out["pass"] = bool(out["after"] == SHA_AFTER and out["changed_lines"] == [48, 121, 122])
    T.write_json(P_S2, out)
    if not out["pass"]:
        raise RuntimeError("apply: written file does not match")
    return {"json": P_S2, "summary": "文档已改，改了第 {} 行，sha256 {}".format(out["changed_lines"], out["after"][:12])}


def run_s5():
    lines = ["DOC1：S1 判据 {}".format(T.get(T.load_json(P_S1) if os.path.exists(P_S1) else None, "criteria"))]
    if os.path.exists(P_S2):
        j = T.load_json(P_S2)
        lines.append("改动：pass={}；改了第 {} 行；改前 {}；改后 {}".format(
            j["pass"], j["changed_lines"], j["before"][:16], j["after"][:16]))
    else:
        lines.append("改动：没有做")
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "文档的 sha256 与事先给定的相同；原文在输出目录里留了一份；三处替换在留的那份上给出事先给定的文字，只动第 48、121、122 行",
    "apply": "文档写出，sha256 与事先给定的相同，只动第 48、121、122 行",
    "S5": "DOC1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "apply": run_apply, "S5": run_s5}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
