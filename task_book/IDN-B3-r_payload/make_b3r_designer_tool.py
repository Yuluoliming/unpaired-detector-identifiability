# -*- coding: utf-8 -*-
"""Build idn_b3r.py from idn_b3.py (designer-side tool): the 34 runs are split into 14 short steps.

argv[1]: idn_b3.py (sha256 checked).  argv[2]: output path.
"""
import hashlib
import sys

SRC_SHA = "49f8d097bf18be63b4accb4713ceb8f530cb392162818d9c92ccb939f41acf08"

CHUNK_CODE = '''# The 34 runs in 14 steps of a few minutes each: five steps of the 3000-step runs, one step per
# 12000-step run, one step for the two paired runs.
CHUNKS = (tuple((i, min(i + 5, 24)) for i in range(0, 24, 5)) + tuple((i, i + 1) for i in range(24, 32))
          + ((32, 34),))


def run_chunk(k):
    """Runs CHUNKS[k] of the plan, appended to S2_runs.json; the earlier chunks must be complete."""
    t0 = time.time()
    TASK.freeze_check(P_S1)
    if not T.load_json(P_SMOKE)["pass"]:
        raise RuntimeError("smoke did not pass")
    lo, hi = CHUNKS[k]
    runs = plan(False)
    recs = T.load_json(P_RUNS)["runs"] if os.path.exists(P_RUNS) else []
    if len(recs) != lo:
        raise RuntimeError("step {} starts at run {} but {} runs are recorded".format(k + 1, lo + 1, len(recs)))
    wd = world(1)
    for i in range(lo, hi):
        recs.append(T.plain(one_run(wd, runs[i], full=True)))
        if not finite(recs[-1]):
            raise RuntimeError("run {} is not finite: {}".format(i + 1, runs[i][0]))
        T.write_json(P_RUNS, {"runs": recs, "n_planned": len(runs), "device": DEV,
                              "script_sha256": TASK.script_sha256(),
                              "wall_s": float(sum(r["seconds"] for r in recs))})
        print("run {}/{} {} b{} seed {} {} steps {} ({:.0f} s)".format(
            i + 1, len(runs), runs[i][0], runs[i][2], runs[i][3], runs[i][4], runs[i][5], recs[-1]["seconds"]))
    return {"json": P_RUNS, "summary": "第 {} 到 {} 次完成，累计 {} 次，本步 {:.0f} s".format(
        lo + 1, hi, len(recs), time.time() - t0)}


def summary_rows('''

STEPS_CODE = '''STEPS = {"S1": run_s1, "smoke": run_smoke}
for _k in range(len(CHUNKS)):
    _name = "S2_{:02d}".format(_k + 1)
    STEPS[_name] = functools.partial(run_chunk, _k)
    EXPECT[_name] = "第 {} 到 {} 次训练完成并写进 S2_runs.json".format(CHUNKS[_k][0] + 1, CHUNKS[_k][1])
STEPS["S3"] = run_s3

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
'''

src = open(sys.argv[1], "rb").read()
if hashlib.sha256(src).hexdigest() != SRC_SHA:
    sys.exit("idn_b3.py is not the expected file")
s = src.decode("utf-8")


def swap(text, old, new):
    if text.count(old) != 1:
        sys.exit("replacement not unique ({}): {!r}".format(text.count(old), old[:60]))
    return text.replace(old, new)


def cut(text, start, end, new):
    """Replace the text from the unique marker start up to and including the unique marker end."""
    if text.count(start) != 1 or text.count(end) != 1:
        sys.exit("marker not unique: {!r} {!r}".format(start[:40], end[:40]))
    i, j = text.index(start), text.index(end) + len(end)
    return text[:i] + new + text[j:]


s = swap(s, '"""IDN-B3 driver -- ', '"""IDN-B3-r driver -- ')
s = swap(s, 'Run only as: "<PY>" -B "<OUT>\\\\idn_b3.py" --step <S1 | smoke | S2 | S3>',
         'Run only as: "<PY>" -B "<OUT>\\\\idn_b3r.py" --step <S1 | smoke | S2_01 ... S2_14 | S3>\n'
         'Rerun of IDN-B3 with the same runs and seeds; the training step is split into 14 short steps.')
s = swap(s, "import math\nimport os\n", "import functools\nimport math\nimport os\n")
s = swap(s, 'TASK = T.Task("IDN-B3", P_HERE,', 'TASK = T.Task("IDN-B3-r", P_HERE,')
s = cut(s, "def run_s2():", "def summary_rows(", CHUNK_CODE)
s = swap(s, '    lines = ["IDN-B3：完成 ', '    lines = ["IDN-B3-r：完成 ')
s = swap(s, '    "S2": "34 次训练都完成，S2_runs.json 写出",\n', '')
s = swap(s, 'S3_summary.json 与 IDN-B3_CLOSING_BLOCK.txt 写出', 'S3_summary.json 与 IDN-B3-r_CLOSING_BLOCK.txt 写出')
s = cut(s, 'if __name__ == "__main__":', "EXPECT))\n", STEPS_CODE)
out = s.encode("utf-8")
with open(sys.argv[2], "wb") as f:
    f.write(out)
print("written", len(out), "bytes; sha256", hashlib.sha256(out).hexdigest())
