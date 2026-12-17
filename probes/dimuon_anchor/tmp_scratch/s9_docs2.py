
from pathlib import Path

def edit_lines(path, fn):
    p=Path(path)
    lines=p.read_text(encoding='utf-8').splitlines(keepends=True)
    out=fn(lines)
    p.write_text(''.join(out),encoding='utf-8')
    print(path,'lines',len(lines),'->',len(out))

def cv(lines):
    out=[]
    for l in lines:
        if l.startswith('> | 40-seed closure |'):
            out.append('> | 40-seed closure | 16-cell training domain: per-cell seed scatter median 4.33% (1.28-13.11%), 12.8x the median quoted error, common mode 89.45% of covariance (77.58% of correlation); adding the three usable 40-200 GeV cells gives 19x19: lambda1 0.6753 (69.34% of correlation), participation ratio 1.9848, high-pT cells scatter 10.73/9.99/19.49%, (3,4) has no J/psi peak so 20x20 is unavailable | \`results/ml/seed40_covariance.json\`, \`results/ml/seed40_covariance_19cell.json\` | "20x20 full-rank covariance" (not available); "76% response-subspace" (npz J); paper 559-562 updated in S9 |\n')
        elif l.startswith('> | Fisher projection, two normalizations |'):
            out.append('> | 19-cell correlation spectrum | lambda1 0.6934, lambda2 0.1205, lambda3 0.0699; participation ratio 1.9848; offdiag mean 0.6518, min 0.1280, max 0.9928; 342/342 positive | results/ml/seed40_covariance_19cell.json corr_spectrum | same 19 cells; 16-cell correlation lambda1 is 0.7758 |\n')
            out.append(l)
        elif l.startswith('> | paper covariance sentence, P2 |'):
            out.append('> | paper covariance sentence, P2 | paper main.tex:559-562 now states the 16-cell training domain, 78% of seed correlation (89% of covariance), the 19x19 extension (leading mode 69%), 10-19% extrapolation scatter, and the unavailable 20x20 | paper/main.tex | resolved in S9; the 19x19 covariance lambda1 is 0.6753, participation ratio 2.0195 |\n')
        else:
            out.append(l.replace("the paper's 549-553 sentence still says only 16 cells are available (P2, not edited)","paper 559-562 updated in S9"))
    return out

edit_lines('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md', cv)

def r32(lines):
    out=[]
    for l in lines:
        if l.startswith('| 1 | 逐 seed 的 closure 只覆盖'):
            out.append('| 1 | 逐 seed 的 closure 覆盖 16 胞训练域（ieta 0-3 × ipt 0-3）；补跑三个 40-200 GeV 外推胞后共 19 胞，可给 19×19；第四个高 pT 胞 (3,4) 无 J/ψ 峰，20×20 仍不可得 | 边界 | hist_validation 的 jpsi 区 n_bins=16；results/ml/closure_seed40_<seed>/hist_validation_highpt.json 补 3 胞；summary.json 中 (3,4) unusable |\n')
        elif l.startswith('| 4 | 存在单一共同模式：'):
            out.append('| 4 | 16 胞训练域存在单一共同模式：λ1 占总方差 89.45%，λ1/λ2 = 18.5，参与比 1.24，120/120 对相关系数为正（最小 0.274）；相关矩阵 λ1 77.58%。含三个外推胞的 19×19 相关矩阵 λ1 69.34%、参与比 1.9848，342/342 对为正 | 存在 | §4；results/ml/seed40_covariance_19cell.json corr_spectrum |\n')
        else:
            out.append(l)
    return out

edit_lines('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/r3_2_seed40_cov_2026-11-04.md', r32)

def proto(lines):
    out=[]
    for l in lines:
        out.append(l)
        if l.startswith('| the set of baselines | expanded |'):
            out.append('| minimum data entries for the high-$p_T$ closure | 2026-11-04 | 20,000 entries skipped all 40--200 GeV cells; 5,000 admits three of four; the fourth has no $J/\\psi$ peak |\n')
    return out

edit_lines('PROTOCOL.md', proto)
