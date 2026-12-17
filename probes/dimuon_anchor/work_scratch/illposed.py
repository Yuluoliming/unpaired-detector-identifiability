import numpy as np, json, pathlib
z = np.load("D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz")
anc = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
print("THE ILL-POSEDNESS, quantified\n")
print(f"{'region':7s} {'truth prior core width':>22s} {'anchor sigma_meas':>18s} {'ratio':>7s}")
for reg in ("jpsi","psi2s","ups1s","z"):
    m = z[f"{reg}__m"]
    q16,q50,q84 = np.percentile(m,[16,50,84])
    w_truth = 0.5*(q84-q16)                       # half of the 16-84 span
    sm = anc["regions"][reg]["inclusive"]["fit"]["sigma"]
    print(f"{reg:7s} {w_truth*1000:19.1f} MeV {sm*1000:15.1f} MeV {w_truth/sm:7.2f}")
print()
print("the loss asks the model to match sigma_sim (truth smeared by response) to")
print("sigma_meas. A response can only WIDEN, so when sigma_truth > sigma_meas the")
print("term is unsatisfiable in the wrong direction and becomes a permanent penalty.")
print()
print("=" * 70)
print("the network itself is a per-muon conditional density with NO mass input,")
print("so it can accept any prior. The limit is the 2-moment objective.")
