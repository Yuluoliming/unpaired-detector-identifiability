# -*- coding: utf-8 -*-
"""Writes the reference readings of the synthetic input and the task book of REV3-r3.
Usage: make_book_r3.py <task_book folder> <reference table of the synthetic input>."""
import io
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
tb, table = sys.argv[1], sys.argv[2]
B = chr(92)
pay = os.path.join(tb, "REV3-r3_payload")

# ---------------------------------------------------------------- reference readings of the synthetic input
rows = io.open(table, encoding="utf-8").read().splitlines()
start = [i for i, l in enumerate(rows) if l.startswith("=== R7(a)")][0]
body = [l for l in rows[start:] if "P3" not in l and not l.startswith("R8g") and "v = a_g" not in l and "eig#" not in l]
STAR = ("R7a Z withQ k=0 rho", "R7a Z withQ k=1 rho", "R7a Z withQ k=2 rho", "R7a Z withQ k=2 post err", "R7a Z noQ k=2 rho",
        "R7a J withQ k=2 rho", "R7a both withQ k=2 rho", "R7a both withQ k=1 rho", "R7a both withQ k=2 post err",
        "R7a both noQ k=2 rho", "R7b both 4grp withQ k=2 rho", "0 0 |", "0.0003 0.03 |", "0.001 0.1 |", "R7e all k=2 rho",
        "R7f k=2 G=0 pT=200 ", "R7f k=2 G=1 pT=1000 ", "R8a Z Z=merged noQ k=2 rho", "R8a Z Z=split noQ k=2 rho",
        "R8a Z Z=split noQ k=2 err", "R8b sigQ=0.001 both Z=merged k=2", "R8b sigQ=0.001 both Z=split k=1",
        "R8b sigQ=0.003 both Z=split k=2", "R8c ", "R8e Z=split k=2 rho", "R8f class 0", "R8f class 1", "R8f class 2", "R8f class 3")
used = {s: 0 for s in STAR}
out = ["# 合成输入上的正确读数（REV3-r3 的已知答案）",
       "# 这些数只属于合成输入 SYN，与真实输入的读数无关。",
       "# 记号：Z / J / both = 只用 Z / 只用 J/ψ / 两者；withQ / noQ = 含 / 不含电荷量；k = 扣噪声的倍数；",
       "#       4grp = 四组；Z=merged / Z=split = Z 的块不分格 / 分格；rho_same / rho_opp = 同向 / 反向的 ρ；",
       "#       sigQ = σ_Q；post err / err = 后验误差；R7(c) 的行是「峰位地板 宽度地板 | a_g0 eps_g0 kappa_g0 a_g1 eps_g1 kappa_g1」的 ρ。",
       "# 行首带 ★ 的行必须逐个数对上；其余行供你定位偏离。",
       "# 容许：ρ 相差不超过 0.001；其他量相对相差不超过 0.5%。",
       "# 有限数筛选之后可用的格数（还没有做 n_b ≥ 100 的筛选）：A-Z 36 格里 35；A-J 48 格里 47；B-Z 不分格 36 格里 36、分格 144 格里 60；B-J 48 格里 48。",
       ""]
for l in body:
    star = [s for s in STAR if l.startswith(s)]
    if star:
        used[star[0]] += 1
    out.append(("★ " if star else "  ") + l)
bad = [s for s, n in used.items() if n != 1]
if bad:
    raise SystemExit("starred rows not found exactly once: {}".format(bad))
os.makedirs(pay, exist_ok=True)
io.open(os.path.join(pay, "SYN_reference.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
n_star = sum(len(re.findall(r"(?<![A-Za-z_0-9])-?\d+\.\d+(?:e[-+]?\d+)?", l)) for l in out if l.startswith("★"))
print("reference rows", len(body), "| starred rows", len(STAR), "| numbers in starred rows about", n_star)

# ---------------------------------------------------------------- task book
src = "OTUS_PROJECT_REV3_INDEPENDENT_RECOMPUTATION_OF_FSH1_AND_FSH2_FOR_DEEPSEEK_2026-11-20.md"
dst = "OTUS_PROJECT_REV3-r3_INDEPENDENT_RECOMPUTATION_OF_FSH1_AND_FSH2_WITH_A_SYNTHETIC_KNOWN_ANSWER_FOR_DEEPSEEK_2026-11-20.md"
tag, suf = "REV3", "-r3"
s = io.open(os.path.join(tb, src), encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
old_dir, old_tick, old_fwd = "studies" + B + tag + B, "studies" + B + tag + "`", "studies/" + tag
s = s.replace(old_dir, "studies" + B + tag + suf + B).replace(old_tick, "studies" + B + tag + suf + "`").replace(old_fwd, old_fwd + suf)
s = s.replace('git commit -m "' + tag + ":", 'git commit -m "' + tag + suf + ":").replace("任务 " + tag + "：", "任务 " + tag + suf + "：", 1)
WT = "ROOT" + B + ".claude" + B + "worktrees" + B + "otus-project-handoff-f7c5e1" + B + "task_book" + B + "REV3-r3_payload"
block = [
    "## 这一次多了一个合成算例（先读这一节）", "",
    "同一份任务前三次运行时，执行者写的脚本每次都有几处没有照规则做，而且自己发现不了。这一次给你一套**合成输入**与它的**正确读数**，让你先验自己的代码，再去算真实输入。", "",
    "- `SYN` = `" + WT + B + "synthetic`。它下面有七个文件，相对路径与 `ROOT` 下的七个输入文件完全相同（`studies" + B + "FSH1" + B + "S2_Z.json`、`S2_J.json`、`S2_Y.json`，`studies" + B + "FSH2" + B + "S2_Z.json`、`S2_J.json`，`_audit" + B + "FND5p" + B + "S2_z.json`、`S3_jpsi.json`），字段的名字与含义也相同，只是区域少（Z 三个，J/ψ 与 Υ 各四个）、数是打乱过的。",
    "- 正确读数：`" + WT + B + "SYN_reference.txt`。这些数只属于合成输入，与真实输入的读数无关。",
    "- 这两处是第一条规则的例外：你可以打开 `SYN` 下的七个文件与 `SYN_reference.txt`。`REV3-r3_payload` 下没有别的东西要读。",
    "- **不要打开以前的输出目录 `ROOT" + B + "studies" + B + "REV3" + B + "`、`ROOT" + B + "studies" + B + "REV3-r" + B + "`、`ROOT" + B + "studies" + B + "REV3-r2" + B + "`，也不要打开任何临时目录。**", "",
    "**做法（它改写第 1 节的第 2、3 步）：**", "",
    "1. 脚本 `OUT" + B + "rev3.py` 把输入的根目录当作命令行参数。同一份代码，根目录给 `SYN` 就算合成输入，给 `ROOT` 就算真实输入。脚本里不许有只对其中一个生效的分支。",
    "2. 先用 `SYN` 运行，输出存成 `OUT" + B + "REV3_table_synthetic.txt`。把 `SYN_reference.txt` 里带 ★ 的每一行与你的数逐个比。容许：ρ 相差不超过 0.001；其他量相对相差不超过 0.5%。",
    "3. 对不上就改代码，再跑，再比。**在合成算例上改代码直到对上，是允许的，也是要求的**；第四条规则里的“不为了对上而改算法”指的是真实输入与那两份文档。每改一次记一笔：改了哪里、之前错在哪条规则上。最多改 8 次。",
    "4. **★ 行全部对上之后**，才用 `ROOT` 运行，输出存成 `OUT" + B + "REV3_table.txt`。从这一刻起代码不再改。然后做第 1 节的第 4 步。",
    "5. **如果改了 8 次仍有 ★ 行对不上：停。**不用 `ROOT` 运行，不打开那两份要核对的文档。报告里写：哪些 ★ 行对不上、各差多少、你怀疑的原因。然后直接做第 6 步（提交）。",
    "6. 报告里加一节“合成算例”：每个 ★ 行的最大偏差；改了几次、每次改的是什么。", "",
    "下面是前三次做错过的规则。它们是规则，不是答案：", "",
    "1. **并组**是第 0 组加第 1 组、第 2 组加第 3 组（24 个参数的第 0 到 5 个加第 6 到 11 个，第 12 到 17 个加第 18 到 23 个）。",
    "2. **地板只加在 J/ψ 的块上。**Z 的块两个地板永远是 0。",
    "3. **噪声贡献是十六项之和**乘 15/16，不再除以 16。",
    "4. **非负化先乘 σ**：M̃ 的第 i 行第 j 列 = M 的第 i 行第 j 列 × σ_i σ_j；把负本征值改成 0；再除回去（除以 σ_i σ_j）。",
    "5. **两个多余参数对应 d_g0 与 d_g1**，是 12 个参数里的第 4 个与第 10 个（从 0 数）。",
    "6. **“全部事例”**时信号数与本底比都换成 `all` 的。",
    "7. git 只提交一次：全部写完之后再提交。", "", ""]
key = "## 第 1 节"
if s.count(key) != 1:
    raise SystemExit("anchor not unique")
s = s.replace(key, nl.join(block) + key)
io.open(os.path.join(tb, dst), "w", encoding="utf-8", newline="").write(s)
bad = sum(1 for c in s if ord(c) < 32 and c not in "\r\n\t")
print("task book written | control characters", bad, "| old folder still named outside the block",
      s.count(old_dir) + s.count(old_tick) - 1, "| new folder named", s.count("studies" + B + tag + suf) + s.count(old_fwd + suf))
