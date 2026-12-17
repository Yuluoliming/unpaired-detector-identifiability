from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RESPONSE_NOTES_ROUND3_2026-11-04.md')
t=p.read_text(encoding='utf-8')
add='''

## 5. R 部分实际改动论文（E1 追加）

备份：paper/main.tex.bak_followup（R 部分改动前，70,388 B，sha256 d93719f5…）。改动共 5 处；最终 paper/main.tex 71,570 B，sha256 a758e3d9…。

### R1 训练耗时（2 处）

- 原句："12 $J/ψ$ cells train in 120~s. The loss falls from $2.68$ at step 1 to"
- 新句："12 $J/ψ$ cells train in 80~s on an RTX~4080 Laptop GPU. The loss falls from $2.68$ at step 1 to"
- 原句："and $f_{tail}=0.06$; the 12 $J/ψ$ cells train in 120~s. There is no"
- 新句："and $f_{tail}=0.06$; the 12 $J/ψ$ cells train in 80~s on an RTX~4080 Laptop GPU. There is no"
- 依据：results/ml/training_walltime.json wall_s=77.8，取整 80 s；实测不在 [100,140] s，按 R1 模板改。

### R2 配对 bootstrap（2 句 / 7 个数）

- 原句："and a mean-log2 difference of $-0.000377$ with interval $[-0.0087,+0.0066]$; the network is better in $54.1%$ of resamples"
- 新句："and a mean-log2 difference of $-0.00038$ with interval $[-0.0088,+0.0067]$; the network is better in $53.5%$ of resamples"
- 原句："while the continuous loss favours the family by $+0.107$ $[+0.009,+0.291]$"
- 新句："while the continuous loss favours the family by $+0.106$ $[+0.010,+0.290]$"
- 依据：results/ml/paired_bootstrap_delivered.json。全部变动在末位/1σ 蒙特卡洛量级，结论（不可区分）不变。

### R3 closure 计数（1 个数）

- 原句："Rerunning the closure on the delivered checkpoint reproduces all 554 recorded values exactly"
- 新句："Rerunning the closure on the delivered checkpoint reproduces all 526 recorded values exactly"
- 依据：results/ml/closure_reproducibility.json n_numeric_leaves_archived=526，n_identical=526，n_differing=0。句子后半“differs only in the timestamp”不精确（重跑多出 common_rho=0.0），只写建议，未改。

### R4 truth 角度性质（未改）

- 三处 1.0e-4、3e-10、0.8% 均未改论文；建议句见 docs/paper_numbers/REPORT_FOLLOWUP_2026-11-04.md 第 3.3 节。
- 依据：results/ml/truth_map_properties.json；逐缪子 φ rms 9.9393e-5，pair φ rms 6.8949e-4，pair pT rms 0.3009%，共同缩放最大方向变化 3.8858e-16 rad（float64）。
'''
if '## 5. R 部分实际改动论文' not in t:
    p.write_text(t+add,encoding='utf-8')
print('ok',len(add))
