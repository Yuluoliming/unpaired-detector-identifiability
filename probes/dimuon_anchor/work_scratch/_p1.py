
import io
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
reps=[]
reps.append(("spectra has no null direction, but one combination is determined about 113 times",
             "spectra has no null direction, but one combination is determined about 96 times"))
reps.append(("""carries $\\pm8$ slices from reference fluctuations, $\\pm4$ from the tail budget,
$\\pm2$ from the truth route and $\\pm2$ from the training seed --- and those are
the only hyperparameter chosen after seeing results. Because those terms are
comparable, we do not headline a slice count: the same model closes between 19 and 26
of 36 slices depending on the tail budget alone.""",
"""moves by eight slices under the reference fluctuation, seven under the tail budget,
three between the two truth routes and three between training seeds --- and the tail
fraction is the only hyperparameter chosen after seeing results. Those ranges do not
add as independent errors, so we do not headline a slice count: the same model closes
between 19 and 26 of 36 slices depending on the tail budget alone."""))
reps.append(("""Scored instead in units of a measured noise floor and a measured identity baseline
--- the construction used by the OTUS study, where the reference fluctuation is common
to both and cancels --- the simulator closes $87\\%$ of the available headroom on the
$J/\\psi$ core mass distribution --- gauges of $0.129$ on the KS distance and $0.295$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity. The pass count
was measuring the anchor, not the model.""",
"""Scored instead in units of a measured noise floor and a measured identity baseline,
where the reference fluctuation is common to both and cancels, the simulator closes,
in the pure-signal $\\pm50$~MeV window of the $J/\\psi$ mass distribution, $96\\%$ of the
available headroom on the KS distance, $94\\%$ on the Wasserstein distance and $98\\%$ on
the core width. We do not quote a full-distribution gauge: without background
subtraction the data's tail inflates the Wasserstein distance, and with sideband
subtraction the signal's own tail is removed as well, so neither number measures the
model. The pass count was measuring the anchor, not the model."""))
reps.append(("simulator's global mass peak is $28\\%$ wider in FWHM than the data's, traceable to a",
             "simulator's global mass peak is $14\\%$ wider in FWHM than the data's, traceable to a"))
reps.append(("between 13 and 27 of 36 as the tail budget varies","between 19 and 26 of 36 as the tail budget varies"))
reps.append(("""What is stable is the peak position, which matches the data to $7\\times10^{-5}$ in
relative terms, and the held-out $\\Upsilon(1S)$ median ratio of $1.005$.""",
"""What is stable is the peak position, which matches the data to $6\\times10^{-6}$,
$2\\times10^{-5}$ and $7\\times10^{-5}$ in relative terms for the $J/\\psi$, $\\psi(2S)$
and $\\Upsilon(1S)$ peaks, and the held-out $\\Upsilon(1S)$ median ratio of $0.979$."""))
for old,new in reps:
    assert s.count(old)==1, ("COUNT", s.count(old), old[:60])
    s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("ok", len(reps))
