# -*- coding: utf-8 -*-
"""Writes the five task books of the rerun G3-r (payload G3Fr_payload, deviation D1) of the formal G3 run (one executor session each, one output folder) from one
template.  In the template a forward slash inside a Windows path stands for a backslash.

usage: python -B make_task_books.py     (refuses to overwrite)
"""
import hashlib
import io
import os

ROOT = "C:/Users/AhrixMarin/Desktop/otus_program"
PAY = ROOT + "/task_book/G3Fr_payload"
BS = chr(92)
PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")
SEGMENTS = (
    ("A", "第零步：池、参考模型、配置、注入表",
     ["S1", "POOL", "REF_ref1", "REF_ref2", "REF_out1", "REF_out2", "VM_1", "VM_2", "VMF", "ASM", "CEN"], None, "约 8 分钟"),
    ("B1", "核的世界：零注入与桶部的六个参数",
     ["PE_K_zero"] + ["PE_K_" + p for p in PARS[:6]], "S4_runs.json", "约 30 分钟，每步 4 到 5 分钟"),
    ("B2", "核的世界：端盖的六个参数",
     ["PE_K_" + p for p in PARS[6:]], "parts/pe_K_eps_g0_4_000_050.npz", "约 26 分钟，每步 4 到 5 分钟"),
    ("B3", "核的世界：小样本、远离零、只用 Z、超出先验",
     ["PE_S_zero", "PE_S_kappa_g0", "PE_S_d_g0", "PE_FAR_1", "PE_FAR_2", "PE_FAR_3", "PE_Z_eps", "PE_BEY_a_1", "PE_BEY_a_2",
      "PE_BEY_a_3", "PE_BEY_kappa_1", "PE_BEY_kappa_2", "PE_BEY_kappa_3"], "parts/pe_K_eps_g1_4_000_050.npz", "约 40 分钟，每步 1 到 5 分钟"),
    ("C", "全模拟的世界、模型不对的四种形式、判定",
     ["FS", "OOF0", "PE_OOF_a", "PE_OOF_b", "PE_OOF_c", "PE_OOF_d", "OOF2", "REP"], "parts/pe_BEY_kappa_033_050.npz", "约 10 分钟"),
)
TEMPLATE = """# otus_project 任务 G3-r-@SEG@：拟合的注入测试，@TITLE@（给 DeepSeek 执行）

日期：2026-11-27
执行者：**新开的 DeepSeek 会话**。
输出目录：`C:/Users/AhrixMarin/Desktop/otus_program/studies/G3-r/`（@OUTSTATE@）

**读完直接从第 1 步开始执行，不等用户回复。最后只输出收尾块，原样。**

**最重要的三条规则：**
1. **两个载荷文件只复制、不编辑。**任何一步打印 `STEP_FAIL`：不重试、不修、不申请更大的权限，直接跑 `S5` 出收尾块，把日志里的报错原文贴在后面，停。
2. **你只在输出目录里新建文件。**不改、不删任何已有文件；不建临时文件；不往别的目录里写。
3. **每条命令都在前台运行并等它结束，不放后台，一次只运行一条。**只测量，不解释；读数是什么都不重跑、不换种子、不改个数。`REP` 这一步写出"G3 不通过"也是读数，照常继续到 `S5`。

---

## 背景（只读，不需要执行）

G3 是拟合流程的注入测试：造知道答案的假数据，加进已知的参数值，看拟合找不找得回来。全部计算在显卡上，由载荷自己做；你不需要写代码。这份任务书是五段里的第 @SEG@ 段（@TIME@）。

记号（逐字展开使用）：`ROOT` = `C:/Users/AhrixMarin/Desktop/otus_program`；`OUT` = `ROOT/studies/G3-r`；`KIT` = `ROOT/src/otus_analysis/taskkit`；`PY` = `ROOT/otus_fastsim/repo/.venv/Scripts/python.exe`；`PAYLOAD` = `ROOT/task_book/G3Fr_payload`（只读）。`ROOT/studies/G3/` 是另一次运行的记录，不读、不动。

| 文件 | sha256 |
|---|---|
| `g3.py` | `@SHA_G3@` |
| `g3core.py` | `@SHA_CORE@` |

## 第 0 节　硬性规则

- **R1**　你只在 `OUT` 下新建文件。所有 Python 进程带 `-B`。
- **R2**　进程只用这一种形式启动，不加重定向、不加管道、不放后台、不设环境变量：`"<PY>" -B "<OUT>/g3.py" --step <步骤名>`。核对文件用：`"<PY>" -B "<KIT>/taskkit.py" sha256 "<文件>"`。
- **R3**　修正次数 0。
- **R4**　同时运行的进程 ≤ 1 个（显卡只有一块）。
- **R5**　状态文件、日志、`parts/` 里的文件由载荷自动写，你不手写、不手改、不删。不读任何数据文件。不另写脚本。
- **R6**　不运行任何 git 命令。

## 第 1 节　执行顺序

@PRE@
@STEPS@
@LAST@. **`--step S5`**。写 `OUT/G3-r_CLOSING_BLOCK.txt` 并打印。

## 第 2 节　收尾

**再写一遍：载荷只复制不编辑，`STEP_FAIL` 就停；你只在 `OUT` 里写；每条命令前台运行、等它结束、一次一条；只测量，不解释；不运行 git。**

把最后一步打印的收尾块（也在 `OUT/G3-r_CLOSING_BLOCK.txt`）**原样**贴出。除收尾块（以及第 1 条规则允许加的报错原文）之外，不输出别的总结、说明或建议。
"""


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    for seg, title, steps, need, how_long in SEGMENTS:
        if seg == "A":
            state = "新建"
            pre = ("1. **核对前提与载荷。**`KIT/taskkit.py` 存在；`OUT` 不存在；`PAYLOAD` 下两个文件的 sha256 与上表相同。任何一项不符：停下报告，不做别的。\n"
                   "2. **新建 `OUT`，把两个载荷文件复制到 `OUT/`。**只用复制命令。")
            first = 3
        else:
            state = "已由前一段建好，接着用"
            pre = ("1. **核对前提。**`OUT/g3.py` 与 `OUT/g3core.py` 的 sha256 与上表相同；`OUT/{}` 存在。任何一项不符：停下报告，不做别的。"
                   "不复制载荷，不新建 `OUT`。").format(need)
            first = 2
        lines = []
        for i, st in enumerate(steps):
            lines.append("{}. **`--step {}`**。最后一行是 `STEP_OK {} …` 才继续。".format(first + i, st, st))
        text = (TEMPLATE.replace("@SEG@", seg).replace("@TITLE@", title).replace("@OUTSTATE@", state).replace("@TIME@", how_long)
                .replace("@SHA_G3@", sha(PAY + "/g3.py")).replace("@SHA_CORE@", sha(PAY + "/g3core.py"))
                .replace("@PRE@", pre).replace("@STEPS@", "\n".join(lines)).replace("@LAST@", str(first + len(steps))))
        text = text.replace("J/ψ", "J@ψ").replace("/", BS).replace("J@ψ", "J/ψ").replace("C:" + BS, "C:" + BS)
        name = "{}/task_book/OTUS_PROJECT_G3R_{}_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md".format(ROOT, seg)
        if os.path.exists(name):
            raise SystemExit("exists already: " + name)
        with io.open(name, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(seg, len(steps), "steps", name)


if __name__ == "__main__":
    main()
