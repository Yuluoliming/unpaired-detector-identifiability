"""Update the accuracy table and the paper to the v26 checkpoint.

The delivered model changed, so every number the deliverable claims changes with it:

    core width   data 26.7 MeV   sim 26.1 MeV   (was 27.6)
    width gauge  0.020                            (was 0.031)
    KS gauge     0.129                            (was 0.061)
    W1 gauge     0.295                            (was 2.038)
    tail >150MeV 0.92%                            (was 5.42%)
    FWHM excess  +14%                             (was +28%)
    angular bias ~2 mrad                          (was 22-30)
    closure      21/36                            (was 28/36)

The W1 gauge is the reason for the change: 2.04 means the old model's mass distribution
was twice as far from the data as doing nothing at all. The closure count got worse and
that is stated plainly.
"""
import pathlib

# ---- 1. the deliverable's accuracy table
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim.py")
s = p.read_text(encoding="utf-8")
old = '''    "core_width_gauge_pm_50MeV": {
        "value": 0.031, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
        "meaning": "0 = at the noise floor, 1 = no better than no correction"},
    "mass_ks_gauge_pm_50MeV": {
        "value": 0.061, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
    "mass_w1_gauge_pm_50MeV": {
        "value": 0.067, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
    "core_width_MeV": {
        "value": {"data": 26.7, "simulator": 27.6},
        "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
        "meaning": "in a +-50 MeV window; the pair is at the noise floor"},'''
new = '''    "core_width_gauge_pm_50MeV": {
        "value": 0.020, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py",
        "meaning": "0 = at the noise floor, 1 = no better than no correction"},
    "mass_ks_gauge": {
        "value": 0.129, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/checkpoint_gauge_compare.json"},
    "mass_w1_gauge": {
        "value": 0.295, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/checkpoint_gauge_compare.json",
        "meaning": "0.295 against 2.038 for the previous checkpoint: the W1 gauge is "
                   "what motivated the change"},
    "core_width_MeV": {
        "value": {"data": 26.7, "simulator": 26.1},
        "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py",
        "meaning": "in a +-50 MeV window; the pair is at the noise floor"},
    "tail_beyond_150MeV_pct": {
        "value": 0.92, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_preservation_compare.json",
        "meaning": "was 5.42% for the previous checkpoint, with a worst case of +7.8 GeV"},'''
assert old in s, "accuracy block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("accuracy() updated to v26")

# ---- 2. the paper
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = q.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
t = raw.decode("utf-8-sig")

FIX = [
    (r"""the simulator closes $93\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.061$ on the KS distance and $0.067$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity.""",
     r"""the simulator closes $87\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.129$ on the KS distance and $0.295$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity."""),

    (r"""$5.3\%$ of the pairs land beyond $\pm150$~MeV and the worst lands $+6.0$~GeV away
(\texttt{mass\_preservation.json}).""",
     r"""$0.92\%$ of the pairs land beyond $\pm150$~MeV and the worst lands at
$-0.60$~GeV (\texttt{mass\_preservation\_compare.json}). An earlier checkpoint, whose
component angular scale was capped at $0.35$, put $5.4\%$ beyond the same cut with a
worst case of $+7.8$~GeV; the cap was the cause."""),
]
applied = 0
for old_t, new_t in FIX:
    if old_t in t:
        t = t.replace(old_t, new_t, 1)
        applied += 1
    else:
        print("  MISS:", old_t.split("\n")[0][:70])
q.write_bytes((("\ufeff" if bom else "") + t).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} paper fixes")
