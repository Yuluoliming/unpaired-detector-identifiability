# -*- coding: utf-8 -*-
"""Sandbox variants of task_book/JPG1_payload/run_all_steps.cmd: the same script with three lines replaced
(output folder, data folder, list of steps) and JPG1_SANDBOX=1 added.  Used only to test the script's paths.
The folder name is still the script's first argument."""
import os

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
SRC = os.path.join(ROOT, "task_book", "JPG1_payload", "run_all_steps.cmd")
HERE = os.path.dirname(os.path.abspath(__file__))
text = open(SRC, "r", encoding="ascii", newline="").read()
assert text.count("\r\n") == text.count("\n"), "the script must have CRLF line ends"
BASE = "%ROOT%\\probes\\2026-11-25_jpg1_cmdtest\\%NAME%"


def variant(tag, steps):
    t = text
    for old, new in (('set "OUT=%ROOT%\\studies\\%NAME%"', 'set "OUT=' + BASE + '"\r\nset "JPG1_SANDBOX=1"'),
                     ('set "DATA=D:\\otus_program_data\\JPG1"', 'set "DATA=' + BASE + '\\data_sandbox"')):
        assert t.count(old) == 1, old
        t = t.replace(old, new)
    lines = t.split("\r\n")
    k = [i for i, ln in enumerate(lines) if ln.startswith('set "STEPS=')]
    assert len(k) == 1
    lines[k[0]] = 'set "STEPS=' + steps + '"'
    open(os.path.join(HERE, "test_" + tag + ".cmd"), "w", encoding="ascii", newline="").write("\r\n".join(lines))


variant("ok", "S1 smoke G_01 G_02 merge")
variant("fail", "G_01 G_02")
print("written")
