import json, pathlib
import numpy as np
print("=== what we actually know about adding the Z to the loss ===\n")
arms = {
 "v7  (no Z, delivered)": None,
 "v8  (Z data-truth, 700 steps)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v8_jpsiz.json",
 "v8b (Z data-truth, 900 steps)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v8b_jpsiz900.json",
 "v8_prior (Z prior-truth)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v8_prior.json",
 "v8c_prior_rw (prior reweighted)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v8c_prior_rw.json",
}
for tag, p in arms.items():
    if p is None:
        print(f"  {tag:32s} 12 J/psi bins, closure 29/36 (30/36 at the 16M cap)")
        continue
    d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
    regs = sorted({b.get("region") for b in d.get("per_bin", [])})
    print(f"  {tag:32s} {d.get('bins_used'):2d} bins {regs}  loss {d.get('final_loss'):.2e}")

print("\n=== the loss share, from the v8b report ===")
rep = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v8b_jpsiz900.json").read_text(encoding="utf-8"))
W = rep.get("w_mu", 1.0); tot={"jpsi":0.0,"z":0.0}; n={"jpsi":0,"z":0}
for b in rep["per_bin"]:
    dm=(b["mu_sim"]-b["mu_meas"])/b["sigma_meas"]
    rr=np.log(b["sigma_sim"]/b["sigma_meas"]) if b.get("region")!="z" else 0.0
    tot[b["region"]] += rr*rr + W*dm*dm; n[b["region"]]+=1
for k in ("jpsi","z"):
    print(f"  {k:5s} {n[k]:2d} bins, sum loss {tot[k]:.5f}, per bin {tot[k]/max(n[k],1):.5f}")
print(f"  Z share of the loss: {tot['z']/(tot['jpsi']+tot['z'])*100:.1f}%")

print("\n=== so what would #8 actually test? ===")
print("""  The Z now enters with a MEASURED, signal-dominated anchor (75.2% signal,
  S/B = 3.0). Previously the case against it rested on S/B = 0.03, which is
  withdrawn. So the open question is no longer 'is the Z measurable' but
  'why does adding it cost 2 slices'.

  The answer we have is the coupling: the Z constraint lives at mu pT 40-200 GeV,
  the J/psi anchors at 5-20 GeV, and both share one trunk. The Z carries only
  8.2% of the loss yet moves the low-pT response by ~4%, which is what a
  shared-parameter system does.

  Therefore #8 is not a retrain -- it is an ARCHITECTURE change: the high-pT
  regime needs its own freedom. The cheapest form is a pT-gated additive
  correction on the log-scale output, i.e. one extra term
      a(pT,eta,q) = a_shared(pT,eta,q) + g(pT) * a_hpt(eta,q)
  with g a fixed sigmoid turning on above ~30 GeV. That costs one head and
  leaves the J/psi kinematics untouched by construction.""")

verdict = {
 "status": "assessed, not built",
 "what_changed": ("the earlier case against the Z rested on S/B = 0.03, which is "
   "withdrawn (the window is 75.2% signal, S/B = 3.0, and that fraction is stable "
   "to 0.05% between two different background models)"),
 "what_is_still_true": ("Gamma/sigma = 3.09 keeps the Z out of the anchor table: its "
   "width cannot measure the resolution. And adding it to the shared-trunk loss "
   "costs 2 slices (29 -> 27) while carrying only 8.2% of the loss"),
 "so_8_is_an_architecture_question": ("the honest #8 is not 'retrain with Z', it is "
   "'give the high-pT regime its own freedom'. The measured evidence says the loss "
   "share is small and the damage is in the low-pT response, which is the signature "
   "of parameter sharing, not of a bad constraint"),
 "cheapest_form": ("a pT-gated additive correction, a = a_shared + g(pT)*a_hpt(eta,q), "
   "with g a fixed sigmoid above ~30 GeV; one extra head, J/psi kinematics untouched "
   "by construction"),
 "what_it_would_establish": ("either the Z can be included without disturbing the "
   "quarkonium calibration -- a positive result that would use the highest-pT data "
   "available -- or it cannot, which bounds the method at mu pT ~ 40 GeV for a second, "
   "independent reason"),
 "cost": "one code change plus a 900-step retrain (about 2 minutes) and a closure run"
}
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ext8_assessment.json").write_text(json.dumps(verdict,indent=1),encoding="utf-8")
print("\nwrote results/ml/ext8_assessment.json")
