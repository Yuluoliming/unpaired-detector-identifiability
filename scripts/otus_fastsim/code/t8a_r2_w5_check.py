"""Check verify/T8a-r2/W5_z_fsr.json against the required field list (m01474)."""
import json
import sys

PATH = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json"


def get(d, dotted):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return "<MISSING>"
        cur = cur[part]
    return cur


def main():
    with open(PATH, encoding="utf-8") as fh:
        d = json.load(fh)
    print("top-level keys:", list(d.keys()))
    req = [
        "e_prime.rel_sigma_pct", "e_prime.rel_mu_pct",
        "generator_vs_eprime.rel_sigma_pct", "generator_vs_eprime.rel_mu_pct",
        "o_vs_e.rel_sigma_pct", "o_vs_e.rel_mu_pct",
        "closure_check.residual_linear_pp", "closure_check.residual_multiplicative_pp",
        "closure_check.rel_sigma_E_O_pct", "closure_check.rel_sigma_Eprime_O_pct",
        "closure_check.rel_sigma_E_Eprime_pct", "closure_check.sum_linear_pct",
        "qed_off.mean_1mx", "qed_off.mean_1mx_on", "qed_off.triggered",
        "s_scan.n_points", "s_scan.s_star_width", "s_scan.s_star_mu",
        "generators.full_sim_12353_gen.n_events", "generators.full_sim_12353_gen.median_GeV",
        "generators.full_sim_12353_gen.sigma68_GeV",
        "generators.fsr_v2_z_post.ks_vs_12353.stat", "generators.fsr_v2_z_post.ks_vs_12353.p",
        "generators.dimuon_zprior.ks_vs_12353.stat", "generators.dimuon_zprior.ks_vs_12353.p",
        "code_defect.status", "hypothesis_double_radiation.triggered",
        "wall_s_total", "primary_cell_set",
    ]
    for k in req:
        print("%-46s %r" % (k, get(d, k)))
    rows = d.get("s_scan", {}).get("rows", [])
    print("s_scan rows:", len(rows))
    for r in rows:
        print("  s=%+.2f rel_mu=%+.5f rel_sigma=%+.5f conv=%s wall=%.1f"
              % (r["s"], r["rel_mu_pct"], r["rel_sigma_pct"], r["converged"], r["wall_s"]))
    print("generators:")
    for name, g in d.get("generators", {}).items():
        print("  %-22s n=%-7d median=%.4f sigma68=%.4f ks=%s"
              % (name, g["n_events"], g["median_GeV"], g["sigma68_GeV"], g["ks_vs_12353"]))
    print("report_text keys:", list(d.get("report_text", {}).keys()))
    for k, v in d.get("report_text", {}).items():
        print("\n[%s]\n%s" % (k, v))
    print("\nwall_breakdown:", json.dumps(d.get("wall_breakdown"), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
