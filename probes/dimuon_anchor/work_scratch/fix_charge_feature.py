"""Fix the charge feature: every gauge script passed q = 0 instead of the real charge.

The model is conditioned on (log pT, eta, q). Passing zeros puts every muon at an
unphysical point of the conditioning space, and the sampled widths come out ~12%
narrower than the simulator's own output (26.8 MeV against 30.1 on the same events).

Found by comparing the deliverable (which does pass the charge) against the gauge
scripts during the selftest. This patches the two scripts whose numbers are in the
paper; the others are flagged for the same treatment.
"""
import pathlib

PATCHES = {
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/gauge_vs_identity.py": (
        '    for mu, seed in ((tA1, 11), (tA2, 12)):\n'
        '        pt, eta, phi = kin(mu)\n',
        '    for mu, seed, q in ((tA1, 11, d["q1"][iA]), (tA2, 12, d["q2"][iA])):\n'
        '        pt, eta, phi = kin(mu)\n',
    ),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/gauge_narrow_window.py": (
        '    for mu, seed in ((tA1, 11), (tA2, 12)):\n'
        '        pt, eta, phi = kin(mu)\n',
        '    for mu, seed, q in ((tA1, 11, d["q1"][iA]), (tA2, 12, d["q2"][iA])):\n'
        '        pt, eta, phi = kin(mu)\n',
    ),
}

for rel, (old, new) in PATCHES.items():
    p = pathlib.Path(rel)
    s = p.read_text(encoding="utf-8")
    assert old in s, f"loop pattern not found in {rel}"
    s = s.replace(old, new, 1)
    old_q = "                torch.zeros(pt.size, dtype=torch.float32), generator=g)"
    new_q = ("                torch.as_tensor(q, dtype=torch.float32), generator=g)")
    assert old_q in s, f"q=0 line not found in {rel}"
    s = s.replace(old_q, new_q, 1)
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"patched {rel}")
