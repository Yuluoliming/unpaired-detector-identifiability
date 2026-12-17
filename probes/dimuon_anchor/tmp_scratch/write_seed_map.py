import yaml, json
from pathlib import Path
anchors = {
 "a": r"the amplitudes $a_0$ and $b$ are constrained to $0.17\%$",
 "b": r"are $0.17\%$, $1.66\%$, $40\%$ and $393\%$ of $\theta_0$ for",
 "c": r"gives $\mathrm{cond}(J_nC^{-1/2})=4.7\times10^{3}$",
 "d": r"so $\sigma_\phi$ is about 2300",
 "e": r"mean $\log^2 r$ $0.0080$ against $0.0074$",
}
base = {"fisher_subsets": {"analytic_theta0|19_usable|measured": {"marginal_pct": [0.16894517417245855, 1.6556404919815069, 40.0863720102745, 392.53723319965155], "cond_Jn": 3190.511643239972, "cond_JnCinvhalf": 4653.914504497619}}}
q = {
 "seed_a_0p17": {"category": "result", "description": "analytic marginal sigma(a0), percent",
   "source": {"kind": "json", "file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json", "path": ["fisher_subsets", "analytic_theta0|19_usable|measured", "marginal_pct", 0]}},
 "seed_b_393": {"category": "result", "description": "analytic marginal sigma(phi), percent",
   "source": {"kind": "json", "file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json", "path": ["fisher_subsets", "analytic_theta0|19_usable|measured", "marginal_pct", 3]}},
 "seed_c_4p7e3": {"category": "result", "description": "weighted condition number cond(J_n C^-1/2), 19 usable cells",
   "source": {"kind": "json", "file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json", "path": ["fisher_subsets", "analytic_theta0|19_usable|measured", "cond_JnCinvhalf"]}},
 "seed_d_2300": {"category": "derived", "description": "sigma(phi) marginal divided by sigma(a0) marginal",
   "expr": "q['seed_b_393'] / q['seed_a_0p17']"},
 "seed_e_0p0074": {"category": "result", "description": "network soft held-out mean squared log-ratio",
   "source": {"kind": "json", "file": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json", "path": ["benchmark_table", "network_soft", "out_of_sample", "mean_log_sq"]}},
 "seed_f_wrong": {"category": "derived", "description": "deliberately wrong seed, removed after N2",
   "expr": "q['seed_e_0p0074'] * 10.0"},
}
occ = [
 {"quantity": "seed_a_0p17", "anchor": anchors["a"], "text": "0.17", "round": "auto", "section": "Abstract"},
 {"quantity": "seed_b_393", "anchor": anchors["b"], "text": "393", "round": "auto", "section": "Abstract"},
 {"quantity": "seed_c_4p7e3", "anchor": anchors["c"], "text": r"4.7\times10^{3}", "round": "auto", "section": "What the resonance anchors determine"},
 {"quantity": "seed_d_2300", "anchor": anchors["d"], "text": "2300", "round": "sig2", "section": "What the resonance anchors determine"},
 {"quantity": "seed_e_0p0074", "anchor": anchors["e"], "text": "0.0074", "round": "auto", "section": "Closure and its limits"},
 {"quantity": "seed_f_wrong", "anchor": anchors["e"], "text": "0.0074", "round": "auto", "section": "Closure and its limits"},
]
out = {"meta": {"task": "N2 seed validation", "paper": "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex", "note": "S-f is temporary and must be deleted after this run"}, "quantities": q, "occurrences": occ}
Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml").write_text(yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=200), encoding="utf-8")
print("wrote", len(Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml").read_text(encoding="utf-8")))
