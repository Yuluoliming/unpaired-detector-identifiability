from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/STATUS_FOLLOWUP.md')
t=p.read_text(encoding='utf-8')
block='''### W6　DONE
- 做了什么：按固定四节写数据侧宽度估计器报告：一句话结论、W0–W5 证据表、对论文 FWHM 段的建议句、没做/不能做。
- 命令：无（写报告）
- 输出：docs/analysis/DATA_WIDTH_ESTIMATORS_2026-11-04.md
- 关键数字：B 峰下 b=0.2545 对 A/inclusive 0.0843/0.0811；A 注入偏置 -0.01%/+0.70%，B2 -4.87%/-7.52%；A 混合 69.956×0.965=67.51，与残差 67.686 差 0.26%；模型 68.564 比 67.6 高 1.3%–1.5%。
- main.tex：未改
- 未做 / 边界：没有独立真值；同号模板、分箱与单 shard/全样本差异未消除；只给建议句，不改论文。

'''
if '### W6　DONE' not in t:
    t=t.replace('### E1　DONE',block+'### E1　DONE')
p.write_text(t,encoding='utf-8')
print('ok')
