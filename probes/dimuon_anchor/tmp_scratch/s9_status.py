
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md')
t=p.read_text(encoding='utf-8')
assert t.count('| S9 | TODO |')==1
t=t.replace('| S9 | TODO |','| S9 | DONE |')
block='''
### S9 DONE
- 做了什么. 给 19×19 协方差补上相关矩阵谱：在 code/ml/seed40_covariance_19cell.py 的 cov_block 后调用 base.corr_spectrum(X)，JSON 增顶层 corr_spectrum 并重跑脚本。把 paper/main.tex:558–566 的 40-seed 段从“只有 16 胞、89% 方差”改为：16 胞训练域 per-cell seed scatter 中位 4.3%（约 13× quoted error），一个共同模式携带 78% 的相关（89% 协方差）；加三个 40–200 GeV 外推胞得 19×19，leading mode 69% 相关，外推胞 scatter 10–19%；第四个高 pT 胞无 J/ψ 峰（n=11,368；3.0–3.2 GeV 仅 2,358 计数），20×20 不可得。同步 CURRENT_VALUES 40-seed 行、r3_2 §0 第 1/4 条、PROTOCOL §2。
- 命令. Copy-Item code/ml/seed40_covariance_19cell.py code/ml/seed40_covariance_19cell.py.bak_s9；Copy-Item results/ml/seed40_covariance_19cell.json results/ml/seed40_covariance_19cell.v1.json；tools.edit 加 corr = base.corr_spectrum(X) 与 "corr_spectrum": corr；py -3.10 code/ml/seed40_covariance_19cell.py；py -3.10 tmp/s9_patch.py；py -3.10 tmp/s9_docs2.py；py -3.10 tmp/fix_cv.py。
- 输出文件. code/ml/seed40_covariance_19cell.py（及 .bak_s9）；results/ml/seed40_covariance_19cell.json（及 .v1.json）；paper/main.tex:558–566；docs/CURRENT_VALUES.md:40、:87–88、:92；docs/r3_2_seed40_cov_2026-11-04.md:13、:16；PROTOCOL.md:40。
- 关键数字. 16 胞：per-cell seed scatter median 4.334%，cov λ1 0.8945，corr λ1 0.7758；19 胞：cov λ1 0.6753/PR 2.0195/λ1/λ2 4.1425，corr λ1 0.6934/PR 1.9848，offdiag 0.1280–0.9928 mean 0.6518，342/342 positive；high-pT scatter 10.73/9.99/19.49%，pass 10/27/15 of 40；19 胞 pass mean 11.20（8–16），16 low-pT 9.90，3 high-pT 1.30；worst19 stat 2.2818%/seed 13.301%/ratio 5.83/cond 3190.5116；16 baseline 0.8533/3.514/4.12/15189.5366。(3,4) n=11,368，3.0–3.2 2,358 计数，锚点 null。
- 与预期核对. 19 胞 corr λ1 69.34%，与任务书要求 leading mode carries 19-cell corr λ1 一致；corr PR 1.9848 与 cov PR 2.0195 分开记录；0.6934 与 0.6753 不互换；16 胞 corr λ1 0.7758 与旧 P2 的 89% 是不同量，论文分写 78% correlation / 89% covariance。论文不再说 20×20 可得，也没有把 19 胞写成 20 胞。
- 修改的文件(含备份). code/ml/seed40_covariance_19cell.py；code/ml/seed40_covariance_19cell.py.bak_s9（11,164 B，sha256 c67904a620a66340f6e42a24045f7b3748300adb93900640c0c1af4ecf32d703）；results/ml/seed40_covariance_19cell.json；results/ml/seed40_covariance_19cell.v1.json（47,616 B，sha256 4a92f9eff7fdc569abc44ccec4c58705066331d0fc57d2a8b1ce8e7c9577ffdd）；paper/main.tex；docs/CURRENT_VALUES.md；docs/r3_2_seed40_cov_2026-11-04.md；PROTOCOL.md。
- 未做·边界. 20×20 仍不可得（(3,4) 无 J/ψ 峰/锚点）；19 胞相关矩阵与协方差矩阵不是同一个谱，两个 λ1 不能互换；论文未重编译（S10）；没有改 seed40_covariance.py 的 16 胞主脚本，只在 19 胞脚本加相关谱；CURRENT_VALUES 第 24 行是 11-03 历史行，未改。
'''
p.write_text(t.rstrip('\n')+'\n'+block,encoding='utf-8')
print('done', len(p.read_text(encoding='utf-8')))
