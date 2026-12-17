"""Build the Chinese EXPLAIN.md and explain_plots.ipynb (detailed)."""

from __future__ import annotations

from pathlib import Path

from render_docs import build_markdown, build_notebook
import run_catalogue

OUT = Path(__file__).resolve().parent

INTRO = """# plots1006 — OTUS 现状图解（2026-10-06，详细版）

**项目是什么。** 我们训练一个**质量盲**的 sliced-Wasserstein 自编码器，用**真实
CMS 2012 开放数据**（J/ψ 与 Z 窗口的异号双缪子）+ MadGraph5+Pythia8 理论先验。模型是
双向的：**decoder** z → x 当快模拟，**encoder** x → z 当 unfolding。两条样本流**没有逐
事例配对**，所以一切训练信号都只是两条**边际分布**的泛函。同一个训练好的对象还必须
**零样本**转移到 Υ(1S/2S/3S)——它从不参与训练、调参、选点或度量设计，这就是「是否学到
了探测器响应本身」的考试。

**三个 RQ 的现状。**

| RQ | 问题 | 当前答案 |
|---|---|---|
| RQ1 识别 | 随机通道是否承载分辨率，还是确定性均值图在造假？ | **否定，且已有窄定理**：不受限的边际匹配一般不能识别（均值图，噪声核）分裂。工作配置是把核外供。 |
| RQ2 转移 | 一个共享的质量盲响应能否在位置**和**宽度上预测未训练共振？ | **分裂**：位置转移（+20.5/+4.1/+6.0 MeV），宽度不转移（235–299 MeV 对 84.4 MeV 参考），且宽度失败定位在均值图的 pair-pT 外推。 |
| RQ3 反演 | 同一对象能否逐事例 x → z 并给出校准不确定度？ | **目前否定**：0.9843 对恒等 1.0000、oracle 0.8099；68% 覆盖 0.0565，校准参考 0.6387。 |

**为什么必然失败（一句话）。** 模型是 `x = M(z) + eps`；任何只由两条边际构成的目标，在保
边际重混合 `(M, p_eps) → (M∘T, p_eps∘T)`（`T#σ = σ`）下取值完全相同——数据里没有任何东西
规定总方差如何在均值图与噪声之间分配。图 2 就是整个论证；图 3 用真实数字展示同一个恒等式。

**怎么用这份 notebook。** 第 1–3 个单元是准备；接着是 **Run 目录**（每个训练臂到底考了
什么：单一受控变量、预声明判据、实测结论）；然后是八张图的逐图讲解；最后是技术附录
（模型、损失、schedule、数据划分、被强制执行的契约）。

**标签。** 除特别说明外，所有数字都是 `artifact-measured`（取自保留的产物）；`source-verified`
表示读自代码或配置；另有 `hypothesis` / `proposal`。权威记录是 `memory.md`，本目录是
2026-10-06 的讨论快照。
"""

TECH_APPENDIX_ZH = """## 技术附录

### 模型

一个共享的 `JointDimuonAutoencoder` 同时服务两个共振；encoder 与 decoder 共享同一套
质量盲参数。每个方向都是**柱坐标下的条件残差流** `[log pT-, η-, φ-, log pT+, η+, φ+]`：

- 每个 flow step 用物理条件网络（MLP：`Linear + LayerNorm + 激活`）预测 **18 个数**：
  6 个有界均值残差、6 个 Gaussian core 的 `log σ`、6 个 Student-t 尾的 `log σ`；
- 均值残差按坐标限幅；噪声是 Gaussian core + 重尾，幅度有逐坐标地板；
- 方位角在 `S¹` 上输运；能量在缪子质量壳上重建；
- 训练用的 4x256 配置共 **830,536 参数**（每方向 415,268，4 层 256 单元、2 个 flow
  step，float32 权重 3.32 MB）；
- 可选**物理核**替代学到的幅度：η 分 bin、随 pT 变化的分辨率定律
  `r = sqrt(a(η)² + (b(η)·pT)²)`，或线性形式 `offset + slope·max(0, pT - knee)`，
  可冻结（`freeze_noise_amplitude: true`）——此时随机 stage 只训练均值图。

### 目标函数

```
loss = beta * x_reco + lamb * z_prior + tau * x_sim   (+ 可选 anchors)
```

- `x_reco`：cycle 重建 `encode(decode(x)) ~ x`，带两个映射噪声的配对 MSE——这一项就是把
  学到的 `σ` 推向 0 的元凶；
- `z_prior`：latent 边际匹配理论先验（sliced-Wasserstein / W1）；
- `x_sim`：解码边际匹配 CMS 数据；
- 可选的一等公民项：`sliced_mass_w1`（pT 切片 conditional mass，Run H）与权重 `kappa`
  的严格 proper Gaussian log score（Run_H_SR）；
- **契约强制执行**：14 维条件向量的显式对质量坐标（index 8）在两个映射里都被掩掉；除非
  显式声明 `allow_mass_anchor`，任何区域不得带非零质量锚；被锚定的 stage 不允许关掉任一
  方向的噪声。

### 训练协议

- Run H 家族三个 stage：**20 / 80 / 80 epoch**，噪声乘法器 `0/0 → 1.0/0.25 → 1.0/0.5`，
  encoder 与 decoder 同一 schedule；
- 验证是**确定性**的（噪声乘法器全零、8192 事例），所以选中的 checkpoint 通常落在
  stage-1 热身；
- 选择分数是归一化目标分数、无硬 gate（gate 在 2026-09 重构中移除；更早的臂有 pass/fail
  gate 与惩罚项）；
- 物理读出在 decoder 的 **native** 乘法器下做，均值图分解在零噪声下做——两者都报告、
  从不混用；
- 单臂 180 epoch、约 4.6–5 h、RTX 4080 Laptop 峰值约 3.2 GiB；HPC3 一张 96 GiB 卡上四臂
  并跑，每臂峰值 3.27 GiB。

### 数据

- 探测器侧：CMS 2012 开放数据异号双缪子；锁定划分，legacy 先验组 2,899,563 个探测器级与
  71,659 个真值级 J/ψ 事例、4,207,696 个探测器级与 800,000 个真值级 Z 事例；
- 诚实的分量感知组：501,317 个真值级 J/ψ、401,718 个真值级 Z，共用同一条探测器流；
- 真值侧：MadGraph5 + Pythia8，开轻子 QED FSR，关 MPI 与强子化，post-shower 稳定裸缪子；
- J/ψ 先验有两种口径，任何域内数字都要随附说明：legacy **手工 smear** 先验（需要的额外
  smear 12.2 MeV，自身 std 26.25 MeV）与**诚实**的分量感知先验（需求 30.0 MeV）——差 2.46 倍；
- Υ 读出使用边带导出的连续谱重权评估先验；
- `check_data_layout.py --all` 会在任何 run 之前用两个 resolver 解析每个 config 的先验并
  检查 HDF5 数据集（2026-10-05 在本机：34 个 config、0 问题）。

### 配对数据计划（2026-10-06 决定）

- 本地 `data/legacy/ppzee.hdf5`：331,699 对电子 truth/reco + 160,000 对测试集——可立即用于
  方法级测试，但末态不是缪子；
- CMS record 12353（2012 DYJetsToLL reduced NanoAOD，30,458,871 事件、8.6 GiB）带
  `Muon_genPartIdx` 与 Muon/GenPart 四动量 → 可提取 Z → μμ 配对样本；教育格式的转换需要
  审计；
- CMS record cms-7744（2012 DYToMuMu 6–15 GeV AODSIM，2,900,587 事件、836.8 GiB）覆盖 Υ
  附近的动量范围，但是连续谱、不是共振；
- Delphes 自生成（MG5 → Pythia8 → 保留 HepMC2 → Delphes）提供低质量对照与**固定真值重放**
  （每区 1000 事件 × 64 detector seeds），这是均值/噪声分解必需的；
- 边界：真实碰撞数据没有可读的真值 partner；模拟配对**用于评估**可保持训练无配对，用于
  训练或标定必须标注「模拟辅助」。
"""

SECTIONS: list[tuple[str, str, list[str]]] = [
    (
        "01_summary_scorecard.png",
        "图 1 — 什么成功了，什么行不通",
        [
            "**成功①（左上）位置转移**：模型是质量盲的（质量坐标被掩掉，由契约测试强制），却把"
            "从未训练的 Υ(1S/2S/3S) 峰位放在 **+20.5 / +4.1 / +6.0 MeV**（A2frozen stage-3 "
            "best），远在 ±30 MeV 带内。",
            "**失败①（右上）宽度**：解码宽度 236 / 278 / 290 MeV，对 84.42 ± 3.12 MeV 参考差 "
            "2.8–3.4 倍。图里实线是**我们自己的拟合**，虚线是 CMS 全 η 的 96 ± 2 MeV"
            "（arXiv:1012.5545）。",
            "**失败②（左下）逐事例反演**：在唯一有配对真相的 ppzee 台（160,000 对留出）上，"
            "encoder 0.9843 对恒等 1.0000、oracle 0.8099——比「什么都不做」只好 1.6%；上游 "
            "OTUS 在同一批事例上是 3.3304。",
            "**失败③（右下）不确定度校准**：68% 覆盖 0.0565，校准参考 0.6387；pull 宽度 20.40 "
            "对 1.05。后验均值无偏，但后验窄一个量级。",
            "一句话：**均值响应是真的，分辨率不是学来的。**",
        ],
    ),
    (
        "02_identifiability_counterexample.png",
        "图 2 — 为什么行不通：同一个边际，两种物理",
        [
            "这是核心解释图，而且**不需要任何真实数据**——它是纯数学，是一个**可证伪的反例**，"
            "而不是「所有无配对方法都不可能」的断言。",
            r"写 $x = a\,z + \sqrt{V-a^2}\,\varepsilon$，$z\sim N(0,1)$，"
            r"$\varepsilon\sim N(0,1)$，$V=1$。",
            "**① 左**：任何 $|a|\\le\\sqrt{V}$ 都给出**完全相同**的 $N(0,V)$ 边际——三条曲线"
            "叠起来无法分辨。",
            "**② 中**：条件结构完全不同。$a=1$ 时分辨率全在均值图里（噪声为零）；$a=0$ 时均值"
            "图是恒等、分辨率全在噪声里。",
            "**③ 右**：唯一守恒的是总量 $Var(x)=Var(M(z))+E[\\sigma^2]$；两项如何分，正是边际"
            "数据不约束的东西。",
            "所以这不是容量或损失工程问题——**信息不在数据里**：任何边际目标在 $T_\\#\\sigma="
            "\\sigma$ 的重混合下取值完全不变。",
            "回到识别只有四条路：配对数据、结构受约束的均值图、外供核、单射条件。",
        ],
    ),
    (
        "03_variance_budget.png",
        "图 3 — 全方差守恒：真实数字",
        [
            "**① 左**：在 D3b checkpoint 把两项分开量：均值图 17.6 MeV、外供核 34.1 MeV，平方和 "
            "38.4 MeV，对 CMS 数据 28.03 MeV（实测 native 38.9 MeV = 1.39×）。**超出的部分是核"
            "自己的标定**，不是映射误差。",
            "**② 右**：预算 `target² - kernel²` 在三种读数下**全为负**（−587 / −364 / −253 "
            "MeV²）。核已经超过目标，均值图**没有份额可分**——这就是「让均值图承担宽度」在开训"
            "之前就先输一步的原因。",
            "口径提醒：现役核隐含 33.97 MeV = 采纳的 J/ψ 目标 23.81 MeV 的 **1.43 倍**；而 "
            "84.42 MeV 是 **Υ(1S)** 的参考（我们自己的拟合），从来不是 J/ψ 的数字。",
            "一句话：**预算已经超支，问题在核的标定，不在分配。**",
        ],
    ),
    (
        "04_noise_channel_dead.png",
        "图 4 — 噪声通道是死的",
        [
            "**① 左**：解码 Υ(1S) 宽度 282 MeV，其中噪声通道只贡献约 15 MeV；CMS 需要 84 MeV。"
            "把噪声整个关掉，1S 宽度只动 ~15/282——宽度烤进了确定性均值图。",
            "**② 右**：学到的幅度塌到地板：core σ 钉在 1e-3 地板，tail σ 从 8.1e-4 降到 "
            "1.75e-4（降 4.6 倍）。",
            "机制（图 2 的实例）：边际目标对分裂无感，优化器就挑最便宜的等价类成员——噪声关掉、"
            "均值图吸收一切。",
            "这就是为什么**唯一能工作的配置是外供核**：这不是偏好，是识别性分析的必然结果。",
        ],
    ),
    (
        "05_refuted_mechanisms.png",
        "图 5 — 五个机制，同一个失败",
        [
            "五个不同的修法，各自带着 **pre-declared 判据**（因此每个都是可证伪的否定结果，不是"
            "事后解释）：学习噪声幅度、cycle 与噪声解耦、加重 per-event 权重、z-space cycle、"
            "严格 proper scoring rule。",
            "全都 FAIL，而且失败方式一致：宽度仍由均值图承担、条件闭合不动、latent KS 从不低于"
            "恒等基准、score 钉在 91.5（8 个坐标全被 floor 截断，幅度梯度恰好为零）。",
            "所以 loss 侧已经穷尽：这是五次对同一个数学事实的独立发现。",
            "它们在文献里都有先例（Neyman–Scott 的方差 MLE 塌缩、盲解卷积、观测等价性、测量误差"
            "的 reliability ratio）——把「我们试了五件事」升级成「一个 70 年经典不可识别性的"
            "实例」。",
        ],
    ),
    (
        "06_ood_pt_extrapolation.png",
        "图 6 — OOD 宽度失败是 pair-pT 外推伪影（真实 artifact）",
        [
            "数据直接读自 `outputs/cms_Joint/upsilon_map_spread/upsilon_map_spread.json`"
            "（I6 审计：D3b best_model、零噪声、1S 20,000 事例分六个 pair-pT 分位）。",
            "**① 左**：最低 pair-pT 分箱残差 std 只有 28 MeV（健康），最高 sextile 达 **373 MeV**。"
            "所以「Υ 宽度 214/235 MeV」不是一个恒定误差，而是**未训练运动学区的崩塌**。",
            "**② 中**：残差均值从 +89 MeV 单调滑到 −164 MeV，在 ~4 GeV 附近变号。",
            "**③ 右**：为什么必然外推——训练区中位缪子 pT 是 13.1 GeV（J/ψ）与 41.0 GeV（Z），"
            "而 Υ(1S) 在 4.67 GeV 的另一端。",
            "结论：修法必须是**pT-分辨的均值图约束**（P3 重设计）或外供的 pT 依赖标定，而不是再"
            "去调核的整体幅度。",
        ],
    ),
    (
        "07_kernel_calibration.png",
        "图 7 — 核标定：成功的一半",
        [
            "**① 左**：knee 20 GeV 的一条定律**同时**命中两个训练区：J/ψ 1.022/1.021/1.021、"
            "Z 1.017/1.005/1.008（三种拟合口径）。这是「外供核」配置背后最硬的技术成果——一条"
            "物理定律同时满足两个质量区。",
            "**② 右**：但估计量口径没对齐。核的 std 33.2 > robust 29.9，而数据 std 28.03 < "
            "robust 29.97。按 robust 标定会让 std 高约 19%——这正是上一次 readout 的预声明带"
            "写错、从而「失败」的原因。",
            "对未见的 Υ(1S)：std E 口径预测 0.744×、std A 口径 0.886×——**都不在带内**，说明两区"
            "标定还不能直接外推到 Υ，需要在 Υ 区验证。",
        ],
    ),
    (
        "08_decision_tree.png",
        "图 8 — 现在在跑什么、什么决定下一步",
        [
            "**唯一在跑的实验**是 HPC3 单卡上的四臂网格：kneeStd / kneeStdA / kneeStdTail10 / "
            "kneeStdTail00。它按设计一次动两个轴——标定估计量（std E vs std A）与核形状"
            "（tail_ratio 0.25 / 0.10 / 0.00）。",
            "预测写在**同一个估计量**里：decoded std 30–36 MeV（现在 1.42×）。**预声明 kill**："
            "若 within-z 宽度已达标而 decoded std 降不到 ~36 MeV，说明估计量从来不是绑定的，"
            "剩余对象是均值图的 ~20 MeV 残差。",
            "三条并行线：**拿配对数据**（ppzee 现在 → CMS record 12353 的 Z→μμ pilot → Delphes "
            "低质量 + 固定真值重放）、**现在就写论文**（窄定理 + 五个否证机制）、**修硬伤**"
            "（84 MeV 出处、失效的 FSR 论点、不可用的 Delphes 默认卡）。",
            "底部是工作规则：**每个新实验必须引入一个外部原料或施加一个结构约束。** 换 "
            "transformer、加深 flow、继续调 loss 都被测量结果排除。",
        ],
    ),
]

NOTES_ZH = """## 数字口径与注意事项

- 图 1/3/4/5/7 是 2026-10-06 的 artifact-measured 快照；图 2 是纯合成数学示例；图 6 直接
  读保留的 artifact。
- 图 1 用合并后的 Υ 位置表（+20.5 / +4.1 / +6.0 MeV）；论文草稿 `paper/main.tex` 仍载较早的
  子集（+21.6 / +2.9 / +6.3 MeV），投稿前必须统一。
- `84.42 ± 3.12 MeV` 是**我们自己**对 CMS 开放数据 Υ 峰的三高斯拟合
  （`experiments/cms_upsilon/figures/cms_upsilon_fit_results.csv`），不是 CMS 官方常数；用它
  作拟合目标的核不能被表述成「未见 Υ 的分辨率预测」。
- 统计与系统误差背景（identity/floor 参考、带 permutation 控制的 conditional spread、
  85–92 MeV 的 checkpoint 展宽）见 `memory.md`、`docs/project_tree.md` v2 与
  `paper/FRAMING.md`。
- 重新生成：中文 `python make_plots.py`、英文 `python make_plots_en.py`；文档与 notebook 由
  `python build_docs.py`、`python build_docs_en.py` 生成。
"""


def main() -> None:
    catalogue = run_catalogue.render("zh")
    detailed_intro = INTRO + "\n\n---\n\n" + TECH_APPENDIX_ZH
    build_markdown(detailed_intro, SECTIONS, catalogue, NOTES_ZH, OUT / "EXPLAIN.md")
    build_notebook(
        detailed_intro, SECTIONS, catalogue, NOTES_ZH, OUT / "explain_plots.ipynb",
        "下面的单元会重新生成全部八张中文图；它自己定位 `make_plots.py`，因此在仓库根目录或"
        "本目录下运行都可以（需要 matplotlib）。",
        "make_plots.py",
    )


if __name__ == "__main__":
    main()
