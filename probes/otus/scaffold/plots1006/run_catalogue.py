"""Bilingual catalogue of the training runs and read-only programmes.

One source of truth for the detailed notebooks (`explain_plots.ipynb`,
`en/explain_plots_en.ipynb`) and the EXPLAIN documents. Every number is
artifact-measured from `memory.md` / `docs/project_tree.md` v2 unless the entry
says otherwise. Labels follow CLAUDE.md section 2.

Common protocol shared by every arm (unless an entry says otherwise):
  * one shared mass-blind model for J/psi and Z; the explicit pair-mass
    coordinate (feature index 8) is masked out of the 14-D condition vector and
    the exclusion is enforced by `run_joint.assert_mass_not_conditioned`;
  * stages alternate a deterministic warmup (noise 0/0) with stochastic stages
    whose per-epoch noise multipliers ramp; validation is deterministic
    (all-zero noise);
  * the selection score is a normalised target score (no hard gates since the
    2026-09 refactor); every reported gauge is quoted against its identity and
    finite-sample-floor references;
  * the Upsilon family is never used for training, tuning, checkpoint selection
    or metric design.
"""

from __future__ import annotations

RUNS: list[dict] = [
    {
        "id": "Run E",
        "period": "2026-09-08",
        "kind": "training",
        "en": {
            "question": "First joint J/psi + Z model: can one shared mass-blind response close both resonances?",
            "protocol": "432 epochs, Legacy hand-smeared J/psi prior (26.25 MeV std vs 28.03 MeV in data). Selected checkpoint = stage-1 deterministic (global epoch 65, noise 0/0).",
            "outcome": [
                "J/psi z->x: mass W1 0.00088 GeV, mass KS 0.017, pair-pT KS 0.052, C2ST 0.62.",
                "Z z->x: mass W1 0.086 GeV, mass KS 0.013, pair-pT KS 0.006, C2ST 0.51.",
                "Stage bests 0.612 (ep65) / 0.666 / 1.618 / 1.194: no stochastic stage ever beat stage 1.",
                "The identity map passes every strict J/psi latent target on that prior (A/B: smeared 34/35 gates, narrow 0/35).",
            ],
            "verdict": "Accepted baseline, with a declared caveat: the in-domain success depended on the pre-smeared prior, so honest-prior unfolding was not demonstrated.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_E/",
        },
        "zh": {
            "question": "第一个 J/psi + Z 联合模型：一个共享的质量盲响应能否同时闭合两个共振？",
            "protocol": "432 epoch；用 legacy 手工 smear 的 J/psi 先验（26.25 MeV std，数据 28.03 MeV）。选中的是 stage-1 确定性 checkpoint（global 65，噪声 0/0）。",
            "outcome": [
                "J/psi z->x：mass W1 0.00088 GeV、mass KS 0.017、pair-pT KS 0.052、C2ST 0.62。",
                "Z z->x：mass W1 0.086 GeV、mass KS 0.013、pair-pT KS 0.006、C2ST 0.51。",
                "各 stage 最优 0.612（ep65）/0.666/1.618/1.194：没有任何随机 stage 赢过 stage 1。",
                "在该先验上恒等映射能通过全部严格 latent 判据（A/B：smeared 34/35 通过，narrow 0/35）。",
            ],
            "verdict": "被接受的基线，但带一个明确 caveat：域内成功依赖预 smear 的先验，诚实先验下的 unfolding 未被证明。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_E/",
        },
    },
    {
        "id": "Run E noise-control arms",
        "period": "2026-09-09/10",
        "kind": "training",
        "en": {
            "question": "Is the late-training degeneration driven by the noise ceiling?",
            "protocol": "Run_E_noiseLowCore / Run_E_noiseLowBoth: 360 epochs, warm-started from Run E stage 1; only the per-stage noise multipliers change.",
            "outcome": [
                "Stage 4 becomes the best checkpoint in both arms (selection score 0.588 / 0.575) against stage-2 0.663 and ~0.78 at stage 3.",
                "eval_loss falls 0.943 -> 0.420 (stage 3) and 0.394 -> 0.360 (stage 4) while the train loss stays flat.",
                "Run_E_noiseLowTail has a config but no history.json (never run).",
            ],
            "verdict": "Lower noise ceilings help the stochastic stages in-domain but do not touch the OOD scale failure. Also the first measurement of 'eval_loss falls, train loss flat'.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_E/Run_E_noiseLow{Core,Both}/",
        },
        "zh": {
            "question": "后期退化是噪声上限造成的吗？",
            "protocol": "Run_E_noiseLowCore / Run_E_noiseLowBoth：360 epoch，从 Run E stage 1 热启动；只改每 stage 的噪声乘法器。",
            "outcome": [
                "两个臂的 stage 4 都成为最优 checkpoint（选择分数 0.588 / 0.575），stage 2 是 0.663、stage 3 约 0.78。",
                "eval_loss 从 0.943 降到 0.420（stage 3）、0.394 降到 0.360（stage 4），而 train loss 一直平。",
                "Run_E_noiseLowTail 只有 config、没有 history.json（从未训练）。",
            ],
            "verdict": "降低噪声上限能改善域内随机 stage，但完全不触及 OOD 尺度失败。也是「eval_loss 下降、train loss 平」的首次测量。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_E/Run_E_noiseLow{Core,Both}/",
        },
    },
    {
        "id": "Run F",
        "period": "2026-09-10",
        "kind": "training",
        "en": {
            "question": "Is the flat train loss a dead objective or the distributional floor? (mechanism validation)",
            "protocol": "100 epochs, 4x256 network, stage list replaced rather than merged, min_events_per_update 4096.",
            "outcome": [
                "Weighted distributional floor 0.452 (Run E) -> 0.239 (Run F); the J/psi terms fall from ~0.34 to ~0.12.",
                "Selected model = stage-1 epoch 20 (score 0.628); stage-2 best ep45 (0.836); global last ep100 (2.013).",
                "Upsilon continuum diagnostic: the 8.5-9.25 GeV excess was prior-continuum shape, not model error (1.756 -> 1.047 after a sideband-derived reweight).",
                "Deterministic checkpoint keeps the 1S width at 116 MeV while the stochastic ones broaden it to 193/285 MeV; a common ~90 MeV downward 1S shift remains.",
            ],
            "verdict": "The flat train loss is the floor (0.239), not a dead objective. Continuum reweighting, not the map, dominated the inclusive Upsilon mass improvement.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_F/",
        },
        "zh": {
            "question": "平的 train loss 是目标函数死了，还是分布下限？（机制验证）",
            "protocol": "100 epoch，4x256 网络，stage 列表用 replace 而非 merge，min_events_per_update 4096。",
            "outcome": [
                "加权分布下限 0.452（Run E）→ 0.239（Run F）；J/psi 项从约 0.34 降到约 0.12。",
                "选中 stage-1 ep20（0.628）；stage-2 最优 ep45（0.836）；全局 last ep100（2.013）。",
                "Upsilon 连续谱诊断：8.5–9.25 GeV 的超出是先验连续谱形状，不是模型误差（边带重权后 1.756 → 1.047）。",
                "确定性 checkpoint 的 1S 宽度 116 MeV，随机 checkpoint 展宽到 193/285 MeV；共同的 ~90 MeV 向下 1S 偏移仍在。",
            ],
            "verdict": "平的 train loss 是下限（0.239），不是死目标。inclusive Upsilon 质量改善主要来自连续谱重权，不是映射。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_F/",
        },
    },
    {
        "id": "Run G / Run_G_tf32",
        "period": "2026-09-10",
        "kind": "training",
        "en": {
            "question": "Does a smaller network (4x128) change anything, and what does TF32 buy?",
            "protocol": "Three stages 20+60+60 = 140 epochs, width halved to 4x128 (218,696 parameters), everything else inherited from Run F.",
            "outcome": [
                "Run G stays strict fp32 and was never trained; only Run_G_tf32 exists (140 epochs).",
                "TF32 probe: matmul max relative error 2.8e-4, loss differences 1e-5..3.7e-4, gradient-norm differences 2e-5..2.6e-4, matmul speedup 1.30x.",
                "The pipeline bottleneck is the sorts inside the sliced-Wasserstein/W1 terms, which TF32 does not touch.",
            ],
            "verdict": "TF32 is a ~1e-4 perturbation and not a throughput lever; it is opt-in and recorded in provenance.json (not bit-comparable with the fp32 record).",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_G_tf32/",
        },
        "zh": {
            "question": "更小的网络（4x128）会不会改变什么，TF32 能买到什么？",
            "protocol": "三 stage 20+60+60 = 140 epoch，宽度减半到 4x128（218,696 参数），其余继承 Run F。",
            "outcome": [
                "Run G 保持严格 fp32 且从未训练；只有 Run_G_tf32 存在（140 epoch）。",
                "TF32 探针：matmul 最大相对误差 2.8e-4，loss 差 1e-5..3.7e-4，梯度范数差 2e-5..2.6e-4，matmul 加速 1.30x。",
                "流程瓶颈是 sliced-Wasserstein/W1 里的排序，TF32 碰不到。",
            ],
            "verdict": "TF32 是 ~1e-4 量级扰动、不是吞吐杠杆；它 opt-in 且记入 provenance.json（与 fp32 记录不逐位可比）。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_G_tf32/",
        },
    },
    {
        "id": "Run H",
        "period": "2026-09-11",
        "kind": "training",
        "en": {
            "question": "Does a pT-sliced conditional mass term fix the per-slice failure, and does the stage-3 tail stage hold?",
            "protocol": "20/80/80 = 180 epochs; noise multipliers stage 1 0/0, stage 2 1.0/0.25, stage 3 1.0/0.5 (encoder and decoder share the schedule); new first-class loss `sliced_mass_w1` (weight default 0 elsewhere).",
            "outcome": [
                "Stage scores degrade monotonically: 0.687 (ep20) / 0.839 (ep90) / 2.017 (ep115), last ep180 2.664; best_model.pt is the stage-1 warmup.",
                "The learned decoder channel collapses: tail_sigma 8.1e-4 (init) -> ~1.8e-4, core_sigma pinned at its 1e-3 floor; effective Upsilon mass noise ~10 MeV (core) against an 84 MeV resolution.",
                "The stage-3 tail breaks the OOD Upsilon peaks: ep180 medians -125/-136/-136 MeV vs -14/-25/-19 at ep90.",
                "Decoding ep180 with tail multipliers 0/0.25/0.5/1.0 leaves the 1S median unchanged, so the shift lives in the deterministic mean map, not in the sampled noise.",
                "Turning the noise off changes the decoded 1S std by ~15 MeV out of 282 MeV.",
            ],
            "verdict": "Run H supplies the project's two clearest measurements: the channel collapses under the marginal objective, and the OOD peak break is in the mean map. Use the stage-2 stochastic checkpoint for transfer; never `last_model.pt`.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H/ (audit in tail_audit/)",
        },
        "zh": {
            "question": "pT 切片的 conditional mass 项能否修好逐切片失败？stage-3 tail stage 稳不稳？",
            "protocol": "20/80/80 = 180 epoch；噪声乘法器 stage 1 = 0/0、stage 2 = 1.0/0.25、stage 3 = 1.0/0.5（encoder/decoder 同一 schedule）；新增一等公民损失项 sliced_mass_w1（其他 config 权重默认 0）。",
            "outcome": [
                "各 stage 分数单调退化：0.687（ep20）/0.839（ep90）/2.017（ep115），last ep180 = 2.664；best_model.pt 是 stage-1 热身。",
                "学到的 decoder 通道塌缩：tail_sigma 8.1e-4（初始）→ ~1.8e-4，core_sigma 钉在 1e-3 地板；对 Υ 的有效质量噪声 ~10 MeV，而分辨率需要 84 MeV。",
                "stage-3 tail 破坏 OOD Υ 峰：ep180 中位数 −125/−136/−136 MeV，而 ep90 是 −14/−25/−19。",
                "用 tail 乘法器 0/0.25/0.5/1.0 解码 ep180，1S 中位数不变——偏移在确定性均值图里，不在采样噪声里。",
                "把噪声完全关掉，解码 1S std 只变 ~15 MeV（共 282 MeV）。",
            ],
            "verdict": "Run H 给出项目最清楚的两个测量：边际目标下通道塌缩；OOD 峰崩坏在均值图里。转移评估用 stage-2 随机 checkpoint，绝不用 last_model.pt。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H/（审计在 tail_audit/）",
        },
    },
    {
        "id": "Run_H_anchor / Run_H_fix",
        "period": "2026-09-11",
        "kind": "training",
        "en": {
            "question": "Can drift control stop the stage-3 collapse and the OOD peak break?",
            "protocol": "Two single-variable arms from Run H. anchor: only the mean-map anchor (MeanMapAnchor, weight 0.5, reference stage 1, a per-coordinate variance-normalised MSE on a fixed reference batch). fix: anchor + cosine LR decay to 5% + weight_decay 1e-4 + EMA 0.999 + stage-3 tail ramp 0.25->0.5 + AdamW moments carried across stages.",
            "outcome": [
                "Anchor contract is enforced: an anchored stage may not switch either map's noise off (`assert_mean_map_anchor_contract`).",
                "Run_H_fix tames the stage-3 in-domain collapse: score mean 1.318 (best 0.803 at ep101, last 1.904) vs Run H's 2.585 (best 2.017, last 2.664).",
                "fix last checkpoint centres the Upsilon peak (+11/-3/+2 MeV) but over-spreads (1S std 0.330 GeV, skew -1.54); its stable checkpoints sit -66/-81/-80 MeV.",
                "anchor-only last (g92) sits at -43/-60/-61 MeV: the anchor freezes the biased stage-1 map instead of centring it.",
            ],
            "verdict": "Drift control slowed the degeneration ~3x but the conditional asymmetry persists; the anchor freezes a bias rather than removing it. Next lever is noise identifiability, not a stronger anchor.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/, outputs/cms_Joint/Run_H_fix/",
        },
        "zh": {
            "question": "漂移控制能否止住 stage-3 塌缩与 OOD 峰崩坏？",
            "protocol": "两个单变量臂，均从 Run H 出发。anchor：只加均值图锚（MeanMapAnchor，权重 0.5，参考 stage 1，在固定参考批次上做逐坐标方差归一 MSE）。fix：锚 + cosine LR 衰减到 5% + weight_decay 1e-4 + EMA 0.999 + stage-3 tail 从 0.25 抬到 0.5 + 跨 stage 携带 AdamW 矩。",
            "outcome": [
                "锚契约被强制执行：被锚定的 stage 不允许关掉任一方向的噪声（assert_mean_map_anchor_contract）。",
                "Run_H_fix 把 stage-3 域内塌缩压下来：分数均值 1.318（最优 0.803 @ep101，last 1.904），对比 Run H 的 2.585（最优 2.017、last 2.664）。",
                "fix 的 last checkpoint 把 Υ 峰居中（+11/−3/+2 MeV）但过展宽（1S std 0.330 GeV，skew −1.54）；其稳定 checkpoint 仍在 −66/−81/−80 MeV。",
                "仅 anchor 的 last（g92）在 −43/−60/−61 MeV：锚把有偏的 stage-1 图冻住了，而不是纠正它。",
            ],
            "verdict": "漂移控制把退化放慢约 3 倍，但条件不对称仍在；锚冻住偏差而非消除偏差。下一个杠杆是噪声可识别性，不是更强的锚。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_anchor/, outputs/cms_Joint/Run_H_fix/",
        },
    },
    {
        "id": "A1 = Run_H_cycleNoNoise",
        "period": "2026-09-23",
        "kind": "training",
        "en": {
            "question": "Is the cycle penalty the binding constraint on the noise channel? (single change: `cycle_decoder_noise: zero`)",
            "protocol": "180 epochs, 20/80/80, identical to Run H except that the decoder noise is zeroed around the cycle reconstruction x_reco (encoder noise and the marginal terms keep their multipliers).",
            "outcome": [
                "In-domain stage bests 0.696 / 0.789 / 0.937 vs Run H's 0.687 / 0.839 / 2.017: the stage-3 collapse is much milder.",
                "Noise budget (256 fixed z, 32 draws): Upsilon 1S within-z robust 10.9 / 10.7 / 10.1 MeV, sigma_within 12.2 / 12.1 / 55.7 MeV - **the pre-declared kill rule (sigma_noise_only < 20 MeV) fires**: the peak channel still carries almost nothing.",
                "J/psi within-z robust 22.5 / 23.5 / 21.6 MeV with noise fraction 0.42 / 0.40 / 0.41, unchanged from Run H.",
                "Upsilon medians improved from Run H's ep180 (-125/-136/-136) to -29/-45/-41 MeV, but stay outside the ±30 MeV band and are inherited from the stage-1 map.",
                "Per-slice J/psi W1/floor 19.0/2.9/8.2/5.7 (stage-2 best) - no improvement over Run H.",
                "On the continuum-reweighted prior the arm is competitive on mass shape (W1 0.040-0.045, KS 0.034-0.050) but the 1S width is 170/195/292 MeV.",
            ],
            "verdict": "The cycle penalty was not binding. Removing it buys stability and prevents the ep-180 blow-up, but the marginal objective stays indifferent to the mean/noise split. Keep the cycle decoupling as a stability measure; identification needs A2 or architecture.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_cycleNoNoise/",
        },
        "zh": {
            "question": "cycle 惩罚是不是噪声通道的绑定约束？（单一改动：cycle_decoder_noise: zero）",
            "protocol": "180 epoch，20/80/80；与 Run H 唯一区别是在 cycle 重建 x_reco 周围把 decoder 噪声置零（encoder 噪声与边际项保留乘法器）。",
            "outcome": [
                "域内 stage 最优 0.696 / 0.789 / 0.937，对比 Run H 的 0.687 / 0.839 / 2.017：stage-3 塌缩温和得多。",
                "噪声预算（256 个固定 z、32 draws）：Υ 1S within-z robust 10.9 / 10.7 / 10.1 MeV，sigma_within 12.2 / 12.1 / 55.7 MeV——**预声明的 kill 条件（sigma_noise_only < 20 MeV）触发**：峰通道几乎没承载任何东西。",
                "J/ψ within-z robust 22.5 / 23.5 / 21.6 MeV，噪声占比 0.42 / 0.40 / 0.41，与 Run H 相同。",
                "Υ 中位数从 Run H ep180 的 −125/−136/−136 改善到 −29/−45/−41 MeV，但仍在 ±30 MeV 带外，且继承自 stage-1 图。",
                "逐切片 J/ψ W1/floor 19.0/2.9/8.2/5.7（stage-2 最优）——相对 Run H 无改善。",
                "在连续谱重权先验上，质量形状有竞争力（W1 0.040–0.045、KS 0.034–0.050），但 1S 宽度是 170/195/292 MeV。",
            ],
            "verdict": "cycle 惩罚不是绑定约束。去掉它买到稳定性、避免了 ep-180 崩坏，但边际目标对均值/噪声分裂仍然无感。cycle 解耦作为稳定性措施保留；识别需要 A2 或架构。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_cycleNoNoise/",
        },
    },
    {
        "id": "A2frozen",
        "period": "2026-09-24/27",
        "kind": "training",
        "en": {
            "question": "Can an externally calibrated (frozen) physics kernel make the channel carry the resolution?",
            "protocol": "The fitted eta-binned pT-dependent kernel is inserted as a floor and then frozen (`freeze_noise_amplitude: true`), so only the mean map trains in the stochastic stages; inherits the A1 cycle decoupling.",
            "outcome": [
                "Noise budget passes the pre-declared G-A criteria: Upsilon 1S within-z robust 86.5-91.6 MeV (2S 93.9-96.7, 3S 95.3-98.4), sigma_noise_only_from_within 91.3-100.9 MeV.",
                "Upsilon peak positions transfer: +20.5 / +4.1 / +6.0 MeV with a best-to-last drift of 1-3 MeV, prior-robust to 0.06 MeV and seed-robust to 1.1 MeV.",
                "But the checkpoint axis is fragile: 85-92 MeV across arms, which is why the checkpoint rule must be declared.",
                "Axis C (conditional closure) still fails badly: native per-slice W1/floor median 44.6 against a gate of 3, and the stage-1 checkpoint is degenerate.",
                "Widths do not transfer: 235-299 MeV against the 84.4 MeV reference.",
            ],
            "verdict": "The decisive positive result for the forward direction (positions + channel amplitude) and the reason 'supply the kernel' became the working configuration. Widths and conditional closure remain open.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2frozen/ (+ seed7/seed99 replicates)",
        },
        "zh": {
            "question": "外部标定（冻结）的物理核能否让通道承载分辨率？",
            "protocol": "把拟合好的 η 分 bin、随 pT 变化的核作为 floor 插入后**冻结**（freeze_noise_amplitude: true），随机 stage 只训练均值图；继承 A1 的 cycle 解耦。",
            "outcome": [
                "噪声预算通过预声明的 G-A 判据：Υ 1S within-z robust 86.5–91.6 MeV（2S 93.9–96.7、3S 95.3–98.4），sigma_noise_only_from_within 91.3–100.9 MeV。",
                "Υ 峰位转移：+20.5 / +4.1 / +6.0 MeV，best-to-last 漂移 1–3 MeV，对先验稳健到 0.06 MeV、对种子稳健到 1.1 MeV。",
                "但 checkpoint 轴脆弱：跨臂 85–92 MeV——所以选点规则必须事先声明。",
                "Axis C（条件闭合）仍严重失败：native 逐切片 W1/floor 中位 44.6，gate 是 3；且 stage-1 checkpoint 是退化的。",
                "宽度不转移：235–299 MeV，参考 84.4 MeV。",
            ],
            "verdict": "前向方向的决定性正结果（位置 + 通道幅度），也是「外供核」成为工作配置的原因。宽度与条件闭合仍未解决。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2frozen/（含 seed7/seed99 复现臂）",
        },
    },
    {
        "id": "A2floor",
        "period": "2026-09-26",
        "kind": "training",
        "en": {
            "question": "Is a learned amplitude (kernel as a floor, no score term) enough? (the control cell for the SR arm)",
            "protocol": "Same kernel floor, `freeze_noise_amplitude: false`, and **no** scoring-rule term - exactly the Run_H_SR amplitude configuration minus the instrument.",
            "outcome": [
                "Zero-noise mean-map spread 29.1 -> 32.8 -> 33.0 -> 15.1 MeV (g20 -> g40 -> g140 -> g180): the map wanders and then contracts with no score present at all.",
                "kernel_only 38.6-45.1 MeV once the channel is on.",
                "Noise budget passes the width and sigma_noise_only criteria.",
                "Axis C (conditional closure) is the worst of the family: 75.1 at the stage best.",
            ],
            "verdict": "Measured on 2026-10-04 as the missing control cell: contraction of the mean map happens with or without the score, so 'the score actively contracts the map' is downgraded to a hypothesis. What survives: the score carries no upward gradient and every live arm is kernel-limited.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/",
        },
        "zh": {
            "question": "让幅度可学（核只作 floor、无 score 项）够不够？（SR 臂的对照格）",
            "protocol": "同一个核 floor，freeze_noise_amplitude: false，且**没有** scoring-rule 项——正是 Run_H_SR 的幅度配置去掉那个仪器。",
            "outcome": [
                "零噪声均值图 spread 29.1 → 32.8 → 33.0 → 15.1 MeV（g20 → g40 → g140 → g180）：完全没有 score 时，均值图一样先漂移后收缩。",
                "通道打开后 kernel_only 38.6–45.1 MeV。",
                "噪声预算通过宽度与 sigma_noise_only 判据。",
                "Axis C（条件闭合）是该族最差：stage 最优处 75.1。",
            ],
            "verdict": "2026-10-04 补测的缺失对照格：均值图收缩与有没有 score 无关，所以「score 主动压窄均值图」降级为 hypothesis。仍成立的是：score 没有向上的梯度，且每个在用臂都受核限制。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/",
        },
    },
    {
        "id": "A2.4 cycle-noise / beta x 5",
        "period": "2026-09-27",
        "kind": "training",
        "en": {
            "question": "Are the cycle-noise policy or a heavier per-event weight the binding constraint?",
            "protocol": "A2cycleNoise: cycle noise left at native instead of zero (one key changed from the frozen arm). A2cycW5native: the per-event (cycle) weight scaled x5 with native cycle noise.",
            "outcome": [
                "Neither arm changes the identification picture: stage scores 0.462 / 0.445 / 0.401 / 0.360 and the decoded width stays where it was.",
                "The prediction that the noise-free cycle was causing over-spreading was refuted.",
            ],
            "verdict": "Two more mechanisms refuted. Together with learned amplitude, z-cycle and the scoring rule, this is the 'five refuted mechanisms' list that I3 explains.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2cycleNoise/, outputs/cms_Joint/Run_H_A2cycW5native/",
        },
        "zh": {
            "question": "cycle 噪声策略或更重的 per-event 权重是绑定约束吗？",
            "protocol": "A2cycleNoise：cycle 噪声保持 native 而非置零（相对冻结臂只改一个 key）。A2cycW5native：per-event（cycle）权重 ×5 且 cycle 噪声 native。",
            "outcome": [
                "两臂都不改变识别图景：stage 分数 0.462 / 0.445 / 0.401 / 0.360，解码宽度原地不动。",
                "「无噪声 cycle 导致过展宽」的预测被否证。",
            ],
            "verdict": "又两个机制被否证。与学到的幅度、z-cycle、scoring rule 合起来，就是 I3 解释的那份「五个被否证机制」清单。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2cycleNoise/, outputs/cms_Joint/Run_H_A2cycW5native/",
        },
    },
    {
        "id": "D3 = Run_H_D3zcycle",
        "period": "2026-10-01",
        "kind": "training",
        "en": {
            "question": "Does a z-space consistency cycle make the encoder invert per event?",
            "protocol": "Adds a cycle in latent space (z -> decode -> encode -> z) on top of the frozen-kernel configuration.",
            "outcome": [
                "Per-validation J/psi `latent_mass_ks_vs_identity` minimum 0.972 - never below the 0.898 identity benchmark.",
                "The decoder stayed healthy (direct gauge 0.098).",
                "The cycle constraint was satisfied while the encoder stayed a no-op on the mass coordinate.",
            ],
            "verdict": "Refuted. Also the measured instance behind I3's corollary 2: a cycle on the marginals is satisfiable without the response being identified.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_D3zcycle/",
        },
        "zh": {
            "question": "z 空间一致性 cycle 能让 encoder 逐事例反演吗？",
            "protocol": "在冻结核配置上加入 latent 空间的 cycle（z → decode → encode → z）。",
            "outcome": [
                "每次验证的 J/ψ latent_mass_ks_vs_identity 最小值 0.972——从未低于恒等基准 0.898。",
                "decoder 保持健康（direct gauge 0.098）。",
                "cycle 约束被满足，而 encoder 在质量坐标上仍是 no-op。",
            ],
            "verdict": "被否证。它也是 I3 推论 2 的实测实例：边际层面的 cycle 可以在响应未被识别的情况下被满足。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_D3zcycle/",
        },
    },
    {
        "id": "D3b",
        "period": "2026-10-04",
        "kind": "training",
        "en": {
            "question": "Does keeping the noise channel live from the FIRST epoch stop the mean map from absorbing the width?",
            "protocol": "180 epochs, 20/80/80, frozen kernel, but the decoder noise is present from epoch 1 instead of being switched on later; the physics readout is evaluated at the native multipliers.",
            "outcome": [
                "Stage scores 4.337 / 4.551 / 3.886; the selected checkpoint is global epoch 180 (stage-3 last).",
                "Zero-noise J/psi mass spread 17.6-19.3 MeV at every scored checkpoint (0.63-0.69x the 28.03 MeV data width, 1.18-1.29x the 14.93 MeV prior).",
                "Native decoded J/psi std 46.7 -> 38.8 MeV (1.66x -> 1.39x data); width_rel_error 0.753 -> 0.152; native selection score 6.047 -> 3.963.",
                "All eight checkpoints are identified on Axis R (including stage 1, where A2frozen's stage 1 is rejected).",
                "Axis C still fails: native per-slice W1/floor 18.6-23.4 against a gate of 3.",
                "Upsilon transfer: +39.8 / +27.9 / +30.9 MeV, 1S std 236 MeV native (214 MeV at zero noise) vs the 84.4 MeV reference.",
                "At this checkpoint the two quadrature terms are 17.6 MeV (mean map) and ~34 MeV (kernel) against 28.0 MeV of data: the residual overshoot is the kernel's own calibration.",
            ],
            "verdict": "The current best in-domain configuration and the arm that made the kernel the identified blocker. It did not produce the M2 positive result.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_D3b/",
        },
        "zh": {
            "question": "让噪声通道从**第一 epoch** 就存在，能否阻止均值图吸收宽度？",
            "protocol": "180 epoch，20/80/80，冻结核；但 decoder 噪声从第一个 epoch 就在，而不是后面才打开；物理读出在 native 乘法器下评估。",
            "outcome": [
                "stage 分数 4.337 / 4.551 / 3.886；选中的是 global epoch 180（stage-3 last）。",
                "每个被打分的 checkpoint 零噪声 J/ψ 质量 spread 都是 17.6–19.3 MeV（数据的 0.63–0.69×，先验 14.93 MeV 的 1.18–1.29×）。",
                "native 解码 J/ψ std 46.7 → 38.8 MeV（1.66× → 1.39× 数据）；width_rel_error 0.753 → 0.152；native selection score 6.047 → 3.963。",
                "八个 checkpoint 在 Axis R 全部 identified（含 stage 1，而 A2frozen 的 stage 1 被判退化）。",
                "Axis C 仍失败：native 逐切片 W1/floor 18.6–23.4，gate 是 3。",
                "Υ 转移：+39.8 / +27.9 / +30.9 MeV；1S std 236 MeV（native）/214 MeV（零噪声），参考 84.4 MeV。",
                "该 checkpoint 的两个平方项是 17.6 MeV（均值图）与 ~34 MeV（核），对 28.0 MeV 数据：超出的部分是核自己的标定。",
            ],
            "verdict": "当前最佳域内配置，也是让「核」成为已识别瓶颈的那个臂。它没有产出 M2 正结果。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_D3b/",
        },
    },
    {
        "id": "Run_H_SR (P1)",
        "period": "2026-10-04",
        "kind": "training",
        "en": {
            "question": "Does a strictly proper scoring rule on the conditional make the spread learnable without pairs?",
            "protocol": "Gaussian log score `(x-mu)^2/(2 sigma^2) + log sigma` at kappa = 0.004 on a 2048-event subset with 2 draws per event; the decoder amplitude is unfrozen so the kernel becomes a floor. 180 epochs, 4.6 h, 92.4 s/epoch = 1.25x D3b.",
            "outcome": [
                "Four of five pre-declared criteria fail: native width_rel_error 0.3849 (<=0.15), vs_identity 0.8169 (<=0.5), Axis C slice median 31.0 (<=12), calibration metric.",
                "The score itself is pinned at 91.5 from epoch 1 to 180: a log score of 91.5 implies an effective scale of 0.074 against a 0.1 relative floor - the term sat on its floor.",
                "Both instrument defects were measured afterwards: the target was unpaired (x and z batches are sampled independently) and the 0.1 floor clamped all eight coordinates (draws' spread 0.0144-0.0306 of the reference std), so the amplitude gradient was exactly zero.",
                "Zero-noise mean-map spread fell to 11.7 MeV, below the 14.8 MeV prior width - over-contraction.",
                "OOD Upsilon peak shifts tripled: +122 / +103 / +111 MeV against D3b's +40 / +28 / +31.",
            ],
            "verdict": "Refuted by its own pre-declared criteria, and re-attributed to two measured instrument defects rather than to scoring rules as such. The toy-level statement that survives: a proper score of a conditional identifies the spread only against a paired target.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_SR/VERDICT.md",
        },
        "zh": {
            "question": "条件分布上的严格 proper scoring rule 能否让 spread 在无配对下可学？",
            "protocol": "Gaussian log score `(x-mu)²/(2σ²) + log σ`，κ = 0.004，2048 事例子集、每事例 2 次解码；decoder 幅度解冻，核降级为 floor。180 epoch，4.6 h，92.4 s/epoch = D3b 的 1.25 倍。",
            "outcome": [
                "五条预声明判据中四条失败：native width_rel_error 0.3849（≤0.15）、vs_identity 0.8169（≤0.5）、Axis C 切片中位 31.0（≤12）、标定判据。",
                "score 本身从第 1 到第 180 epoch 一直钉在 91.5：91.5 的 log score 对应有效尺度 0.074，而相对 floor 是 0.1——该项一直坐在自己的地板上。",
                "之后测出两个仪器缺陷：目标是无配对的（x、z 批次独立采样），且 0.1 floor 在全部 8 个坐标上截断（draws spread 只有参考 std 的 0.0144–0.0306），因此幅度梯度恰好为零。",
                "零噪声均值图 spread 掉到 11.7 MeV，低于先验宽度 14.8 MeV——过收缩。",
                "OOD Υ 峰偏移翻三倍：+122 / +103 / +111 MeV，对比 D3b 的 +40 / +28 / +31。",
            ],
            "verdict": "被自己的预声明判据否证，并重新归因到两个实测仪器缺陷，而不是 scoring rule 本身。玩具层面幸存的说法：条件分布的 proper score 只在有配对目标时能识别 spread。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_SR/VERDICT.md",
        },
    },
    {
        "id": "Run_H_kneeKernel (S2')",
        "period": "2026-10-04/05",
        "kind": "training",
        "en": {
            "question": "Can ONE kernel law with a multiple-scattering plateau plus a linear rise satisfy J/psi and Z simultaneously and predict Upsilon?",
            "protocol": "Single controlled change from D3b: the kernel spec becomes `offset + slope * max(0, pT - knee)` with knee = 20 GeV, fitted on J/psi + Z only. 180 epochs (resumed from global 141 after a stop).",
            "outcome": [
                "Axis R passes: J/psi within-z robust 29.9 MeV against the required 30.0 (ratio 0.996), sigma_noise_only 33.2 MeV; Z 2048.4 against 2537.6 (0.807).",
                "The physics readout fails as pre-declared: native total 43.7 / 42.9 / 40.8 / 39.8 MeV against the declared 28-35 MeV band.",
                "Why the band was wrong (measured): sqrt(17.6^2 + 30.0^2) = 34.8 mixed a robust target with a std decode; the estimator-consistent value is sqrt(20.5^2 + 33.2^2) = 39.0, which is what was measured.",
                "The kernel's robust width is 29.9 MeV but its std is 33.2 MeV (Gaussian core + 25% Student-t tail), while CMS data has std 28.03 below its robust 29.97 - so matching the robust denominator overshoots the std by ~19%.",
                "Axis C is unchanged to slightly worse (median 24.1, gate 3); Z conditional closure is essentially at the gate (3.15).",
                "OOD: the selected stage-1 checkpoint is worse than D3b (+71 / +57 / +58 vs +40 / +28 / +31) even though the channel amplitude is now correct.",
            ],
            "verdict": "S2' did not produce M2. What it established: the knee law is a genuine single-law calibration; once the amplitude is calibrated the decoded width is governed by the kernel SHAPE and by the ~20 MeV the mean map still carries. Next lever: tail_ratio, then the mean map. Write the next arm's criteria in ONE estimator.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeKernel/",
        },
        "zh": {
            "question": "一条带多重散射平台 + 线性上升的核定律，能否同时满足 J/ψ 与 Z，并预测 Υ？",
            "protocol": "相对 D3b 的唯一改动：核谱改为 `offset + slope * max(0, pT - knee)`，knee = 20 GeV，仅用 J/ψ + Z 拟合。180 epoch（中途停止后从 global 141 resume）。",
            "outcome": [
                "Axis R 通过：J/ψ within-z robust 29.9 MeV，要求 30.0（比 0.996），sigma_noise_only 33.2 MeV；Z 2048.4 对 2537.6（0.807）。",
                "物理读出按预声明失败：native 总计 43.7 / 42.9 / 40.8 / 39.8 MeV，声明带为 28–35 MeV。",
                "带错在哪（已实测）：sqrt(17.6² + 30.0²) = 34.8 把 robust 目标和 std 解码混在一起；估计量一致的值是 sqrt(20.5² + 33.2²) = 39.0——正是实测值。",
                "核的 robust 宽度 29.9 MeV，但 std 是 33.2 MeV（Gaussian core + 25% Student-t 尾）；而 CMS 数据 std 28.03 低于其 robust 29.97——所以对齐 robust 会让 std 高约 19%。",
                "Axis C 基本不变到略差（中位 24.1，gate 3）；Z 的条件闭合基本在 gate 上（3.15）。",
                "OOD：选中的 stage-1 checkpoint 比 D3b 更差（+71 / +57 / +58 对 +40 / +28 / +31），尽管通道幅度现在是对的。",
            ],
            "verdict": "S2' 没有产出 M2。它确立的是：knee 定律是真正的单定律标定；幅度一旦校准，解码宽度由核的**形状**和均值图仍带着的 ~20 MeV 决定。下一个杠杆是 tail_ratio，然后是均值图。下一个臂的判据必须写在**同一个估计量**里。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeKernel/",
        },
    },
    {
        "id": "kneeStd four-arm grid",
        "period": "2026-10-05/06 — RUNNING",
        "kind": "training",
        "en": {
            "question": "With the estimator fixed, which axis moves the decoded width: the calibration target or the kernel shape (tail_ratio)?",
            "protocol": "Four arms on one HPC3 GPU (each peaks at 3.27 GiB of ~96 GiB; the pipeline is launch-bound): kneeStd (std E: J/psi 23.81 MeV, Z 2.884 GeV, tail 0.25), kneeStdA (std A: 28.06 MeV, tail 0.25), kneeStdTail10 (std E, tail 0.10), kneeStdTail00 (std E, tail 0.00). Configs extend kneeKernel; kernel spec and tail_ratio are the only changes. Fitter defects fixed first: a hardcoded robust metric, a missing intercept in the linear solve, and no target-residual fixed point / Newton re-centring.",
            "outcome": [
                "Read-only fit results (knee 20 GeV): std_E -> J/psi 0.02434 (1.022x), Z 2.9321 (1.017x); std_A -> 0.02866 (1.021x), 2.8994 (1.005x); robust_F reproduces the shipped kernel to three digits (1.021x / 1.008x).",
                "Upsilon std predictions: std_E 0.0628 GeV (0.744x the 84.42 MeV reference), std_A 0.0748 GeV (0.886x).",
                "Prediction in one estimator: channel std 24.34 MeV (E arms) with the mean map at the D3b 17.6-20.5 MeV band -> decoded std 30-36 MeV (1.07-1.28x data) against 1.42x now.",
                "Pre-declared kill: if the decoded std does not fall below ~36 MeV while the within-z width is demonstrably at its target, the estimator was never binding and the mean map's ~20 MeV residual is - which points at the pT-resolved map constraint (P3 redesign, I6).",
            ],
            "verdict": "Running. This is the only live training experiment; its readout decides whether the remaining blocker is the kernel shape or the mean map.",
            "artifacts": "configs_joint/cms_Joint_runH_kneeStd*.yaml, scripts_joint/run_grid.sh",
        },
        "zh": {
            "question": "估计量修好之后，哪个轴能推动解码宽度：标定目标还是核形状（tail_ratio）？",
            "protocol": "单张 HPC3 GPU 上四臂（每臂峰值 3.27 GiB / ~96 GiB；流程是 launch-bound）：kneeStd（std E：J/ψ 23.81 MeV、Z 2.884 GeV、tail 0.25）、kneeStdA（std A：28.06 MeV、tail 0.25）、kneeStdTail10（std E、tail 0.10）、kneeStdTail00（std E、tail 0.00）。config 继承 kneeKernel，只有核谱与 tail_ratio 不同。先修好了 fitter 的三个缺陷：硬编码 robust 口径、线性解缺截距、没有目标残差不动点/牛顿重定心。",
            "outcome": [
                "只读拟合结果（knee 20 GeV）：std_E → J/ψ 0.02434（1.022×）、Z 2.9321（1.017×）；std_A → 0.02866（1.021×）、2.8994（1.005×）；robust_F 三位有效数字复现现役核（1.021× / 1.008×）。",
                "Υ 的 std 预测：std_E 0.0628 GeV（84.42 MeV 参考的 0.744×）、std_A 0.0748 GeV（0.886×）。",
                "单一估计量下的预测：通道 std 24.34 MeV（E 两臂），均值图按 D3b 的 17.6–20.5 MeV → 解码 std 30–36 MeV（1.07–1.28× 数据），现在是 1.42×。",
                "预声明 kill：若 within-z 宽度已达标而 decoded std 降不到 ~36 MeV，说明估计量从来不是绑定的，剩下的是均值图 ~20 MeV 残差——指向 pT-分辨的均值图约束（P3 重设计，I6）。",
            ],
            "verdict": "在跑。唯一 live 的训练实验；它的 readout 决定剩余瓶颈是核形状还是均值图。",
            "artifacts": "configs_joint/cms_Joint_runH_kneeStd*.yaml, scripts_joint/run_grid.sh",
        },
    },
    {
        "id": "ppzee paired bench",
        "period": "2026-09-07 / 10-04",
        "kind": "benchmark",
        "en": {
            "question": "With paired truth available, does the encoder unfold per event with calibrated uncertainty?",
            "protocol": "Z->ee simulation with per-event truth/reco pairs: 331,699 pairs (160,000 held out for testing). Detector resolution rms(mass(x)-mass(z)) = 2.6515 GeV; the oracle (best correction fitted on the pairing) is 0.8099.",
            "outcome": [
                "Encoder residual_rms_vs_identity 0.9843 (stage-2) / 0.9808 (stage-1) against identity 1.0000 and upstream OTUS 3.3304 - the encoder beats the predecessor by 3.4x but does not invert the response.",
                "It removes 85% of the global mass bias (mean residual -0.104 GeV vs identity -0.699 GeV) while making the per-event scatter 2% worse (std 2.608 vs 2.558 GeV).",
                "Error decomposition: 95.5% of the residual is detector-inherited and common-mode (corr 0.953). Per-muon log-pT errors: detector 13.6% anti-correlated (rho = -0.69, mostly differential and mass-inert) vs encoder 5.0% correlated (rho = +0.97, common-mode and mass-moving).",
                "P2 paired calibration: 68% coverage 0.0565 [0.0554, 0.0577] against a same-n/same-D null of 0.6387; 95% coverage 0.1034 against 0.8988; pull width 20.40 against a null of 1.0499; PIT U-shaped at 692 binomial sd. The posterior mean is unbiased; the posterior is far too narrow (median inferred width 0.137 GeV).",
            ],
            "verdict": "The project's only paired reference, and the reason RQ3 is a measured negative rather than an assumption. It is the bench where the new paired samples (CMS Z->mumu, Delphes) will be tested for the correct final state.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/ppzee/ (error_decomposition/, quantile_calibration/)",
        },
        "zh": {
            "question": "在有配对真相的地方，encoder 能否逐事例反演并给出校准的不确定度？",
            "protocol": "Z→ee 模拟，逐事例 truth/reco 配对：331,699 对（160,000 留作测试）。探测器分辨率 rms(mass(x)−mass(z)) = 2.6515 GeV；oracle（在配对上拟合的最优修正）= 0.8099。",
            "outcome": [
                "encoder residual_rms_vs_identity 0.9843（stage-2）/0.9808（stage-1），恒等 1.0000，上游 OTUS 3.3304——比上一代好 3.4 倍，但没有反演响应。",
                "它去掉 85% 的全局质量偏置（平均残差 −0.104 GeV，恒等是 −0.699 GeV），同时让逐事例散布变差 2%（std 2.608 对 2.558 GeV）。",
                "误差分解：95.5% 的残差是探测器继承的共模（corr 0.953）。单缪子 log-pT 误差：探测器 13.6% 反相关（ρ = −0.69，主要是差模、对质量不敏感）对 encoder 5.0% 相关（ρ = +0.97，共模、推动质量）。",
                "P2 配对校准：68% 覆盖 0.0565 [0.0554, 0.0577]，同 n/同 D 的 null 是 0.6387；95% 覆盖 0.1034 对 0.8988；pull 宽度 20.40 对 null 1.0499；PIT 呈 U 形，偏离 692 个二项式 sd。后验均值无偏；后验严重过窄（推断宽度中位 0.137 GeV）。",
            ],
            "verdict": "项目唯一的配对参考，也是 RQ3 成为实测否定（而非假设）的原因。新的配对样本（CMS Z→μμ、Delphes）将在这个台上用正确的末态重测。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/ppzee/（error_decomposition/、quantile_calibration/）",
        },
    },
    {
        "id": "P0-P4 programme",
        "period": "2026-10-04",
        "kind": "programme",
        "en": {
            "question": "Is the missing object a better loss (P1), a measurement criterion (P2), an architecture (P3), or a calibration target (P4)?",
            "protocol": "P0 CPU toys; P1 one GPU arm (= Run_H_SR); P2 the conditional-spread criterion (unpaired legs + the ppzee paired bench); P3 the mean-map architecture question; P4 the calibration target.",
            "outcome": [
                "P0: with one observation per event and a mean map that can hit it, the argmin over sigma is 0.01 for the log score, CRPS and the energy score alike; a correctly specified mean recovers the truth exactly (1.000). Toy with planted truth: the marginal objective collapses to 0.314 while the log score recovers 1.033 +/- 0.020 (5/5 seeds).",
                "P0 extension (with a kernel floor): an unpaired target shrinks the mean map to 0.052 of its true spread and removes the scale's z-dependence (0.097 vs 0.611); with the kernel floor the kappa=0 control recovers the spread just as well (1.022 vs 1.024) - so the score adds nothing once the floor is there.",
                "P1 refuted (see Run_H_SR) with two measured instrument defects; P2 delivered and is the paper's claim 1 (identity/floor references, permutation control, same-n/same-D nulls); P3 trigger inverted (the map now over-contracts, so a cap aims the wrong way); P4 adopted: J/psi target 23.81 MeV (std quadrature), Z 2.884 GeV, with the robust reading 30.02 MeV and the primary source ~31 MeV as systematics.",
                "P4 also corrected a long-standing error: 84 MeV is the Upsilon(1S) reference (our own fit, 84.42 +/- 3.12 MeV), not a J/psi number; and the kernel as shipped implies 33.97 MeV = 1.43x the adopted J/psi target.",
            ],
            "verdict": "The programme's productive inversion: the missing object is not a loss but the mean map plus the kernel's calibration target. Five mechanisms are now refuted with pre-declared criteria.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/{toy_identifiability,single_observation_limits,toy_unpaired_score,conditional_spread,Run_H_SR}/, docs/calibration_target_2026-10-04.md",
        },
        "zh": {
            "question": "缺的是更好的损失（P1）、测量判据（P2）、架构（P3），还是标定目标（P4）？",
            "protocol": "P0 CPU 玩具；P1 一个 GPU 臂（= Run_H_SR）；P2 conditional-spread 判据（无配对腿 + ppzee 配对台）；P3 均值图架构问题；P4 标定目标。",
            "outcome": [
                "P0：每事例只有一个观测、且均值图能命中它时，σ 的 argmin 对 log score、CRPS、energy score 都是 0.01；设定正确的均值则精确恢复（1.000）。有植入真值的玩具：边际目标塌到 0.314，而 log score 恢复 1.033 ± 0.020（5/5 种子）。",
                "P0 扩展（加核 floor）：无配对目标把均值图压到真实 spread 的 0.052，并去掉尺度的 z 依赖（0.097 对 0.611）；有核 floor 时 κ=0 对照同样恢复（1.022 对 1.024）——floor 在场后 score 没有额外贡献。",
                "P1 被否证（见 Run_H_SR），并测出两个仪器缺陷；P2 交付，是论文的 claim 1（identity/floor 参考、permutation 控制、同 n/同 D 的 null）；P3 触发条件反向（均值图现在过收缩，加 cap 方向反了）；P4 采纳：J/ψ 目标 23.81 MeV（std 平方和）、Z 2.884 GeV，robust 读数 30.02 MeV 与文献 ~31 MeV 作为系统误差。",
                "P4 还纠正了一个长期错误：84 MeV 是 Υ(1S) 参考（我们自己的拟合 84.42 ± 3.12 MeV），不是 J/ψ 数字；现役核在 J/ψ 处隐含 33.97 MeV = 采纳目标的 1.43 倍。",
            ],
            "verdict": "该程序最有价值的反转：缺的不是损失，而是均值图与核的标定目标。五个机制现在都带着 pre-declared 判据被否证。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/{toy_identifiability,single_observation_limits,toy_unpaired_score,conditional_spread,Run_H_SR}/, docs/calibration_target_2026-10-04.md",
        },
    },
    {
        "id": "I2 / I3 / I6 (read-only)",
        "period": "2026-10-04/05",
        "kind": "read-only",
        "en": {
            "question": "Which claims can be settled without GPU time?",
            "protocol": "I2 two-resonance joint kernel calibration; I3 the formal non-identifiability note; I6 the Upsilon zero-noise width audit (the source of figure 6).",
            "outcome": [
                "I2 refuted the planned global kernel rescale (0.701) before any GPU time: a single `offset + slope*pT` law solved exactly on J/psi + Z predicts Upsilon(1S) at 0.367x. Median muon pT: J/psi 13.14, Z 40.96, Upsilon(1S) 4.67 GeV; required per-muon log-pT amplitudes 0.01371 / 0.03936 / 0.01262 (flat between 4.7 and 13.1 GeV).",
                "I2 also produced the knee law that Run_H_kneeKernel then tested, and disclosed that the shipped kernel's Upsilon 0.86 is not a prediction: upsilon1s 0.084 is one of its three fit targets.",
                "I3: re-mixing invariance proves every marginal-only objective is exactly invariant under (M, p_eps) -> (M o T, p_eps o T) with T#sigma = sigma, so the split is not identified without pairs, a constrained mean map, a supplied kernel or an injectivity condition. Measured instances: the shuffled decode reproduces every marginal gauge bit-for-bit (mass KS 0.23198, energy distance +0.00358).",
                "I6: the Upsilon zero-noise width is a pair-pT extrapolation artefact - residual std 27.5 MeV in the lowest pair-pT bin rising to 372.7 MeV in the top sextile, with the bias flipping from +88.7 to -163.9 MeV.",
            ],
            "verdict": "Three claims closed at zero GPU cost, and two of them changed the plan (S2 was dropped; P3's redesign got a per-pT target).",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/{kernel_joint_calibration,kernel_knee_fit,upsilon_map_spread}/, docs/non_identifiability_2026-10-04.md",
        },
        "zh": {
            "question": "哪些结论可以不用 GPU 时间就定下来？",
            "protocol": "I2 双共振联合核标定；I3 形式化不可识别性笔记；I6 Υ 零噪声宽度审计（图 6 的来源）。",
            "outcome": [
                "I2 在任何 GPU 时间之前就否证了计划的全局核重标（0.701）：单一 `offset + slope*pT` 定律用 J/ψ + Z 精确求解后预测 Υ(1S) 只有 0.367×。中位缪子 pT：J/ψ 13.14、Z 40.96、Υ(1S) 4.67 GeV；所需单缪子 log-pT 幅度 0.01371 / 0.03936 / 0.01262（在 4.7 与 13.1 GeV 之间是平的）。",
                "I2 还产出了后来被 Run_H_kneeKernel 测试的 knee 定律，并披露现役核的 Υ 0.86 不是预测：upsilon1s 0.084 是它的三个拟合目标之一。",
                "I3：重混合不变性证明任何仅依赖边际的目标在 (M, p_ε) → (M∘T, p_ε∘T)、T#σ = σ 下取值完全相同，因此无配对、无约束均值图、无外供核、无条件单射时分裂不可识别。实测实例：把解码配对打乱后所有边际 gauge 逐位复现（mass KS 0.23198、energy distance +0.00358）。",
                "I6：Υ 零噪声宽度是 pair-pT 外推伪影——最低 pair-pT 分箱残差 std 27.5 MeV，最高 sextile 升到 372.7 MeV，偏置从 +88.7 翻到 −163.9 MeV。",
            ],
            "verdict": "零 GPU 成本关掉三个结论，其中两个改变了计划（S2 被放弃；P3 重设计拿到逐 pT 目标）。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/{kernel_joint_calibration,kernel_knee_fit,upsilon_map_spread}/, docs/non_identifiability_2026-10-04.md",
        },
    },
    {
        "id": "A0 metrics line",
        "period": "2026-09-23 / 10-01",
        "kind": "read-only",
        "en": {
            "question": "Can validation and checkpoint selection be made noise-aware without letting a degenerate checkpoint win?",
            "protocol": "A0.1-A0.3: a noise-aware validation metric plus an opt-in `validation_noise_budget` block; A0.4: the response scorecard with two axes (R: identification, C: conditional closure).",
            "outcome": [
                "A0.3 refuted the naive fix in 8 of 8 arms: scoring at the checkpoint's own native noise does not let the stochastic checkpoint win - the zero-noise pick was already deterministic.",
                "A0.4 scorecard over 12 arms rejects the deterministic warmup that naive noise-aware selection picks, and ranks arms on Axis R and Axis C separately.",
                "The budget/mass-anchor contracts are enforced by tests (`assert_mass_not_conditioned`, `assert_no_mass_anchor`, `assert_mean_map_anchor_contract`).",
            ],
            "verdict": "Selection must be reported on an explicit noise policy; the scorecard is the reusable instrument and a deliverable of the paper.",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/, scripts_joint/{rescore_validation,fixed_z_noise_budget}.py",
        },
        "zh": {
            "question": "能否让验证与选点感知噪声，同时不让退化 checkpoint 获胜？",
            "protocol": "A0.1–A0.3：噪声感知验证指标 + opt-in 的 validation_noise_budget 块；A0.4：双轴 response scorecard（R 轴识别、C 轴条件闭合）。",
            "outcome": [
                "A0.3 在 8/8 臂上否证了朴素修法：在该 checkpoint 自己的 native 噪声下打分并不能让随机 checkpoint 获胜——零噪声选点本来就已经是确定性的。",
                "A0.4 scorecard 覆盖 12 个臂，拒绝朴素噪声感知选点挑中的确定性热身，并在 R 轴与 C 轴上分别排序。",
                "预算/质量锚契约由测试强制执行（assert_mass_not_conditioned、assert_no_mass_anchor、assert_mean_map_anchor_contract）。",
            ],
            "verdict": "选点必须在显式的噪声策略下报告；scorecard 是可复用仪器，也是论文的一项交付物。",
            "artifacts": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/, scripts_joint/{rescore_validation,fixed_z_noise_budget}.py",
        },
    },
]


def render(lang: str) -> str:
    """Render the catalogue as markdown in the requested language."""
    if lang not in {"en", "zh"}:
        raise ValueError("lang must be 'en' or 'zh'")
    header = (
        "## Run catalogue — what each run actually studied\n"
        if lang == "en"
        else "## Run 目录 —— 每个 Run 到底研究了什么\n"
    )
    note = (
        "Protocol shared by all arms: stages alternate a deterministic warmup (noise 0/0) "
        "with stochastic stages whose noise multipliers ramp per epoch; validation is "
        "deterministic; the selection score is a normalised target score with no hard "
        "gates; the explicit pair-mass coordinate is masked out of the condition vector and "
        "the exclusion is enforced by a contract test; the Upsilon family is never used for "
        "training, tuning, selection or metric design. Every number below is "
        "artifact-measured unless the entry says otherwise.\n"
        if lang == "en"
        else
        "所有臂共享的协议：stage 交替「确定性热身（噪声 0/0）」与「噪声乘法器逐 epoch 抬升的随机 "
        "stage」；验证是确定性的；选择分数是归一化目标分数、无硬 gate；显式的对质量坐标被掩掉并由"
        "契约测试强制；Υ 家族从不用于训练、调参、选点或度量设计。以下数字除特别说明外均为 "
        "artifact-measured。\n"
    )
    labels = {
        "en": ("**Tests / question.** ", "**Protocol.** ", "**Measured.** ", "**Verdict.** ", "**Artifacts.** "),
        "zh": ("**考的是什么.** ", "**协议.** ", "**实测.** ", "**结论.** ", "**产物.** "),
    }[lang]
    parts = [header, note]
    for run in RUNS:
        body = run[lang]
        parts.append(f"### {run['id']} — *{run['period']}* ({run['kind']})\n")
        parts.append(f"{labels[0]}{body['question']}\n")
        parts.append(f"{labels[1]}{body['protocol']}\n")
        parts.append(labels[2] + "\n")
        parts.extend(f"- {item}" for item in body["outcome"])
        parts.append(f"\n{labels[3]}{body['verdict']}\n")
        parts.append(f"{labels[4]}`{body['artifacts']}`\n")
    return "\n".join(parts)
