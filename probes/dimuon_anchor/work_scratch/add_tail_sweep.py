"""The tail budget dominates the headline count: say so everywhere it is quoted.

A sweep over the only hyperparameter chosen after seeing results gives

    f_tail 0.02 -> 13/36   0.04 -> 27/36   0.06 -> 22/36   0.08 -> 20/36

a spread of fourteen slices, which exceeds the reference fluctuation (+/-8), the
truth-route difference (+/-2) and the seed scatter (+/-1) combined. The count is
therefore not a measurement of model quality; it is a function of a nuisance
parameter. This edits the abstract, the significance paragraph, the uncertainty
discussion and the results, and moves the headline quantitative claim to the peak
positions, which do not depend on the tail model.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # ---- abstract: the count is no longer the headline
    (r"""carries $\pm8$ slices from reference fluctuations, $\pm2$ from the truth route and
$\pm1$ from the training seed. The simulator closes 22 of 36 slices within $10\%$
(28 at $2\sigma$). We state the boundary rather than a single accuracy number:""",
     r"""carries $\pm8$ slices from reference fluctuations, $\pm2$ from the truth route and
$\pm1$ from the training seed --- and a further $\pm7$ from the tail budget, which is
the only hyperparameter chosen after seeing results. Because that last term dominates,
we do not headline a slice count: the same model closes between 13 and 27 of 36 slices
depending on the tail budget alone. What is stable is the peak position, which agrees
with the data to $0.0006$--$0.0075$ percentage points and does not depend on the tail
model.

We state the boundary rather than a single accuracy number:"""),

    # ---- significance paragraph
    (r"""The practical consequence is an unpaired-trained fast simulator whose accuracy is
reported as a boundary: 22 of 36 development slices close within $10\%$, 28 at
$2\sigma$, and the held-out $\Upsilon(1S)$ median ratio is $1.005$.""",
     r"""The practical consequence is an unpaired-trained fast simulator whose accuracy is
reported as a boundary. The boundary is not a slice count --- that number moves between
13 and 27 of 36 as the tail budget varies, so it cannot carry the claim. What is
stable is the peak position, which matches the data to $7\times10^{-5}$ in relative
terms, and the held-out $\Upsilon(1S)$ median ratio of $1.005$."""),

    # ---- the uncertainty discussion: put the tail sweep first, not last
    (r"""The training seed is the one contribution that was not propagated at first and now
is.""",
     r"""The largest contribution is the one that was chosen, not measured. The tail budget
$f_{\rm tail}$ is the only hyperparameter selected after seeing results, and a sweep
about the delivered value moves the count from $13/36$ at $0.02$ through $27/36$ at
$0.04$ to $22/36$ at the delivered $0.06$ and $20/36$ at $0.08$
(\texttt{tail\_sweep.json}). A spread of fourteen slices exceeds every other
contribution combined. The count is therefore a function of a nuisance parameter and
not a measurement of the model, which is why the paper reports it as a range and
carries the quantitative claim on the peak positions instead. The choice of $0.06$ was
made by a replay restricted to in-sample bins and is recorded in
\texttt{PROTOCOL.md}; the sweep shows what that choice costs in interpretability.

The training seed is the one contribution that was not propagated at first and now
is."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} tail-sweep edits")
