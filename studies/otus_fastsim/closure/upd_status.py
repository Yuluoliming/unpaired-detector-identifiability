import io,sys
sys.stdout.reconfigure(encoding='utf-8')
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_STATUS.md'
s=io.open(p,encoding='utf-8').read()
s=s.replace('| V1 K5 bootstrap | IN_PROGRESS | k5-recheck（task-3）：79 格中 77 已完成（76 格 ×200 次 + 1 格 ×100 次），剩 2 个低统计格按 100 次补跑；JSON 未落盘 |',
            '| V1 K5 bootstrap | DONE | k5-recheck（task-3）：79/79 格完成（3 格按 30 min 规则用 100 次）；196 条目全部复现 T4c K5（max |Δpull| 6.96e-6）；|pull|≥3 条数 22（原）/16（只改筛选）/0（只换 bootstrap 误差）/9（两者），期望 0.53/0.40/0.53/0.40；bootstrap 墙钟 6,310 s；JSON=verify/T8a-r/V1_k5_bootstrap.json |')
s=s.replace('| V9 报告 | IN_PROGRESS | docs/T8a-r_REPORT.md 组装中（§1–§12）；STATUS 本文件 |',
            '| V9 报告 | DONE | docs/T8a-r_REPORT.md（27,052 字符，§0–§12，无占位）；STATUS 本文件 |')
s=s.replace('- 墙钟：V2 15.6 s、V3 <1 min、V4 ~3 min、V5 153.6 s + 149.5 s + 54.9 s、V6 2,856 s、V7 链与闭合约 1.6 h、V8 链约 3,300 s（两波并行）+ 拟合 ~2 min；合计约 3.5 h（上限 12 h）。',
            '- 墙钟：V1 6,310 s（bootstrap）+ 变体重算 11 s；V2 15.6 s；V3 <1 min；V4 ~3 min；V5 153.6 s + 149.5 s + 54.9 s；V6 2,856 s；V7 链与闭合约 1.6 h；V8 链约 3,300 s（两波并行）+ 拟合 ~2 min；合计约 5.3 h（上限 12 h）。')
s=s.replace('- 并发：≤ 11 进程（V7 链 2 + V8 链 2 + V1 3 + V5 若干），未超 R6 上限。',
            '- 并发：峰值 ≤ 11 进程（V1 用 6 workers，与其他步骤错峰），未超 R6 上限。')
io.open(p,'w',encoding='utf-8').write(s)
print(len(s))
print('V1 DONE' in s, 'V9 DONE' in s, '5.3 h' in s)