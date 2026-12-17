from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS_FOLLOWUP.md')
t=p.read_text(encoding='utf-8')
add='''

### W0　DONE
- 做了什么：用估计器 B 的 1/2/3 阶边带多项式与估计器 A 的逐胞二次本底，分别测 m=M0 处本底高度 B 与信号峰高 H 之比 b；并用 inclusive 拟合的产额与宽度做独立算术核对。
- 命令：py -3.10 code/ml/width_estimators/w0_background_fraction.py
- 输出：results/ml/width_estimators/w0_background_fraction.json
- 关键数字：单 shard 260,068 事例 raw FWHM 69.923 MeV；估计器 B b=0.1350/0.2545/0.2545（1/2/3 阶），预测 raw/signal=1.100/1.193/1.193，实测 69.923/60.867=1.149；估计器 A b=0.08426，预测 1.0616；inclusive 核对 b=(B/S)·σ√(2π)/window=0.08107（B/S=1.0875，σ=31.224 MeV，window=1.05 GeV）。
- 未做 / 边界：b 的常数本底公式对弯曲本底只是近似；B 的 2/3 阶多项式在峰下外推明显高于 A 与 inclusive。

### W1　DONE
- 做了什么：把估计器 A 的模型形式（高斯+二次本底）直接用于全局直方图（全样本 0.5 MeV、全样本 1 MeV、单 shard 1 MeV），另做双高斯+二次与 Crystal Ball+二次。
- 命令：py -3.10 code/ml/width_estimators/w1_global_model_fits.py
- 输出：results/ml/width_estimators/w1_global_model_fits.json
- 关键数字：raw FWHM 全样本 0.5/1 MeV =72.028/72.696，单 shard 1 MeV=69.923；单高斯拟合 FWHM 78.852/74.735/74.949；双高斯 72.707/72.470/73.085；Crystal Ball 75.780/73.603/73.802；χ²/ndf 1.6–45.4。
- 未做 / 边界：全局单高斯是对逐胞混合的错设，拟合宽度不能当作估计器 A 的 12 胞混合；它只说明"全局用 A 的形式"落在 70 以上，不落在 61 一侧。

### W2　DONE
- 做了什么：12 个训练胞逐胞用估计器 B 的 1/2/3 阶边带多项式减本底，再按计数相加，量 FWHM。
- 命令：py -3.10 code/ml/width_estimators/w2_cellwise_estimatorB.py
- 输出：results/ml/width_estimators/w2_cellwise_estimatorB.json、w2_cellwise_shapes.npz
- 关键数字：12 胞 raw 和 71.842 MeV；1/2/3 阶减本底后 67.669/65.955/66.182 MeV；负 bin 数 1521/1216/1211。
- 未做 / 边界：0.5 MeV 分箱；同样本在 1 MeV 下为 67.509/66.595/66.585（临时核对，未写入 JSON）。

### W3　DONE
- 做了什么：12 个训练胞逐个用估计器 A 的二次本底（不替换高斯），减本底后按计数相加，量 FWHM；同时给高斯混合的 2.355σ 宽度。
- 命令：py -3.10 code/ml/width_estimators/w3_cellwise_estimatorA.py
- 输出：results/ml/width_estimators/w3_cellwise_estimatorA.json、w3_cellwise_estimatorA.npz（含逐胞 residual）
- 关键数字：12 胞 raw 和 71.842 MeV；只减二次本底后 67.686 MeV；高斯混合（2.355σ 口径）69.956 MeV；0.965 修正后 67.51 MeV，与 67.686 相差 0.26%。
- 未做 / 边界：残差里仍有统计涨落与负 bin；本底系数来自同一拟合，和 A 的 σ 不独立。

### W4　DONE
- 做了什么：用 14 个同号对 shard（54,051,396 对）在 anchor 质量网格上建同号模板，按 |m-M0|>60 MeV 边带归一到异号，减本底后量 FWHM；扫描边带起点 40/60/80/100 MeV、窗口 ±150/±250 MeV；另做单 shard 260k 与 1 MeV 变体。
- 命令：py -3.10 code/ml/width_estimators/w4_samesign_template.py
- 输出：results/ml/width_estimators/w4_samesign_template.json、w4_samesign_template.npz
- 关键数字：全样本 raw 72.028 MeV；±150/60 减同号后 63.853 MeV（scale 2.433，边带 SS/OS=0.411，峰下 b=0.1397）；边带起点扫描 62.481/63.853/65.684/66.373；窗口扫描 63.853/66.069/66.069/67.483（对应 150/60、150/80、150/100、250/60 等，详见 JSON）；单 shard 260k ±150/60=62.800；1 MeV 全样本 64.423。
- 未做 / 边界：同号模板形状在 J/ψ 峰下可能与异号本底不同；结果对边带起点和窗口敏感（62.5–67.8），不能单独定论。

### W5　DONE
- 做了什么：已知答案注入。信号用 12 胞高斯混合（真值 69.956 MeV）或 W3 逐胞 residual 形状（真值 67.686 MeV），本底用 W4 同号模板，按 b=0.08426（A/inclusive）加，事例数取全样本 ±150 MeV，50 次泊松 toy；分别跑估计器 A（逐胞拟合再混合）与 B（全局 1/2/3 阶边带多项式）。
- 命令：py -3.10 code/ml/width_estimators/w5_injection.py 50；py -3.10 code/ml/width_estimators/w5_injection.py 50 0.08425583101151028 w3；另跑 b=0.2545 的 20-toy 交叉核对
- 输出：results/ml/width_estimators/w5_injection.json、w5_injection_w3.json、w5_injection_b0p2544740286967972.json
- 关键数字：高斯真值 69.956：A 69.949（-0.01%，σ=0.053），B2 66.550（-4.87%，σ=0.388），B1 68.287（-2.39%）；W3 形状真值 67.686：A 68.163（+0.70%，σ=0.052），B2 62.595（-7.52%，σ=0.338），B1 65.286（-3.54%）。b=0.2545 交叉核对：A -0.07%，B2 -4.86%。
- 未做 / 边界：信号真值形状由数据侧估计器构造（W3）或由 A 的模型构造（高斯），不是独立真值；同号本底模板归一化有系统不确定性；50 toy 的统计误差远小于该系统的模型误差。
'''
if '### W0　DONE' not in t:
    p.write_text(t+add,encoding='utf-8')
print('appended',len(add))
