
import json
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND8_STATUS_2026-11-07.md")
t=p.read_text(encoding="utf-8")
agg=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_consistent_round8.json",encoding="utf-8"))
net=agg["network"]
L=[]
L.append("")
L.append("## I6 - FSR self-consistency: network, family, Fisher")
L.append("")
L.append("Kernel: results/ml/fsr_kernel_round8_nominal.json (particle gun, pT independent). All runs below use the post-fix code/ml/fsr.py boost; earlier runs used a non-Lorentzian scaling and are discarded.")
L.append("")
L.append("Commands (repository root, PYTHONPATH=code, DIMUON_ANCHOR_DATA=work):")
L.append("")
L.append("    py -3.10 code/ml/fit_anchors_v2.py --regions jpsi --steps 700 --n-pairs 200000 --components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --ftail 0.06 --mu-err 0.045 --w-mean 200 --mean-limit-bc 0.002 --seed S --tag r8_fsr_sS --truth-source data --fsr-kernel results/ml/fsr_kernel_round8_nominal.json")
L.append("    py -3.10 code/ml/validate_hist.py --ckpt results/ml/neural_response_r8_fsr_sS.pt --n-resample 120000 --kin-cap 16000000 --fsr-kernel results/ml/fsr_kernel_round8_nominal.json --out results/ml/r8_fsr_sS_closure")
L.append("    py -3.10 code/ml/rerun_same_estimator.py --ckpt results/ml/neural_response_r8_fsr_sS.pt --hist-validation results/ml/r8_fsr_sS_closure/hist_validation.json --fsr-kernel results/ml/fsr_kernel_round8_nominal.json --n-resample 120000 --out results/ml/r8_fsr_sS_soft_closure.json")
L.append("    py -3.10 code/ml/rochester_baseline_matched.py --seeds 11,12,13,14,15 --maxiter 500 --n-truth 60000 --fsr-kernel results/ml/fsr_kernel_round8_nominal.json --out results/ml/fsr_family_round8_nominal.json")
L.append("    py -3.10 code/ml/rochester_baseline_matched.py --seeds 11,12,13,14,15 --maxiter 500 --n-truth 60000 --fsr-kernel results/ml/fsr_kernel_round8_variant.json --out results/ml/fsr_family_round8_variant.json")
L.append("    py -3.10 code/ml/fsr_fisher.py --refit results/ml/fsr_family_round8_nominal.json --out results/ml/fsr_fisher_round8_nominal.json")
L.append("    py -3.10 code/ml/fsr_fisher.py --theta 0.0063154296374,0.00035530833505,0.00013218885926,1.3691831119e-05 --out results/ml/fsr_fisher_round8_variant.json")
L.append("    py -3.10 code/ml/fsr_consistent_round8.py")
L.append("")
L.append("Network, three seeds (delivery configuration plus the nominal kernel):")
L.append("")
L.append("| seed | final loss | min loss / delivered 9.2e-4 | hist closure | soft pass (ratio_fit_fit) | soft pass (ratio_soft_fit) | held-out hist | held-out soft |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
for r in net:
    L.append("| %s | %.6f | %.3f | %d/36 | %d/36 | %d/36 | %d/20 | %d/20 |" % (
        r["tag"], r["final_loss"], r["min_loss_over_delivered"], r["closure"]["n_pass"],
        r["soft_closure"]["pass_fit_fit"], r["soft_closure"]["pass_soft_fit"],
        r["heldout_hist"]["pass"], r["heldout_soft"]["pass"]))
L.append("")
L.append("Per-region hist closure: seed 0 jpsi 6/16, psi2s 2/10, ups1s 1/10; seed 1 5/16, 1/10, 1/10; seed 2 6/16, 2/10, 1/10. Median hist ratios: jpsi 0.770/0.882/0.885, psi2s 0.709/0.782/0.806, ups1s 0.690/0.708/0.767. Soft median ratio_soft_fit 0.9636/1.0030/1.0116. This is worse than the delivered model (21/36 hist, 30/36 soft): applying the unconditional per-muon kernel to mass-rebuilt data truth does not restore the closure and degrades the histogram estimator.")
L.append("")
L.append("Family, five seeds (matched protocol, same nominal kernel):")
L.append("")
nf=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_nominal.json",encoding="utf-8"))
vf=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_family_round8_variant.json",encoding="utf-8"))
L.append("| kernel | soft pass per seed (of 20) | hist pass per seed (of 20) | soft representative | hist representative |")
L.append("|---|---|---|---:|---:|")
for lab,d in (("nominal",nf),("variant",vf)):
    rows=[(f["seed"],s["pass"],h["pass"]) for f,s,h in zip(d["fits"],d["soft"]["per_seed"],d["hist"]["per_seed"])]
    L.append("| %s | %s | %s | %d/20 median %.4f | %d/20 median %.4f |" % (
        lab, ", ".join(str(x[1]) for x in rows), ", ".join(str(x[2]) for x in rows),
        d["table1_family"]["soft"]["pass"], d["table1_family"]["soft"]["median_abs_log"],
        d["table1_family"]["hist"]["pass"], d["table1_family"]["hist"]["median_abs_log"]))
L.append("")
L.append("Nominal family median parameters: a0 %.6f GeV (%.4f%%), b %.6f GeV^-1, sigma_eta %.3e, sigma_phi %.3e. Variant: a0 %.6f GeV (%.4f%%), b %.6f GeV^-1, sigma_eta %.3e, sigma_phi %.3e." % (
    nf["fits"][0]["params"]["a0"], 100*nf["fits"][0]["params"]["a0"], nf["fits"][0]["params"]["b_per_GeV"],
    nf["fits"][0]["params"]["sigma_eta"], nf["fits"][0]["params"]["sigma_phi"],
    vf["fits"][0]["params"]["a0"], 100*vf["fits"][0]["params"]["a0"], vf["fits"][0]["params"]["b_per_GeV"],
    vf["fits"][0]["params"]["sigma_eta"], vf["fits"][0]["params"]["sigma_phi"]))
L.append("")
L.append("Training residuals on the 12 training cells (median / max): network FSR seed 0 0.732%/2.093%, seed 1 0.437%/2.026%, seed 2 0.842%/3.290%; family nominal 5.653%/10.102%, variant 5.576%/7.855%; delivered no-FSR reference 0.505%/1.229% (paper quotes 0.47%) and family no-FSR 4.5%.")
L.append("")
L.append("Fisher at the nominal family median point: fixed-rho a0 0.23018% (theta0 baseline 0.16895%), free margins [0.04604, 1.48835, 2784.46, 895836.4]%, cond_F4 167979.9; fixed-total interval 0.0-0.5497%. Variant: fixed-rho a0 0.20714%, free margins [0.04143, 1.52362, 134.25, 15147.64]%, cond_F4 182070.9; fixed-total 0.0-0.6315%. The conditional a0 margin is stable (0.23% vs 0.17%); the free-rho margins blow up because the shifted point is near-degenerate in sigma_eta/sigma_phi.")
L.append("")
L.append("Bug note: the first FSR pass used code/ml/fsr.py _pair_velocity with gamma=E/m after clipping beta, which is not a Lorentz boost; truth masses reached 8.4 GeV. It was fixed to gamma=1/sqrt(1-beta^2) (backup code/ml/fsr.py.bak_round8_boost) and every FSR result here was regenerated. Round 7's FSR numbers used the old path and are superseded by this section.")
L.append("")
L.append("BLOCKED: no. The I6 convergence stop condition was not triggered: min loss over delivered is 1.7-2.3, far below 10x.")
p.write_text(t+"\n".join(L)+"\n",encoding="utf-8")
print("I6 appended",len(L),"lines")
