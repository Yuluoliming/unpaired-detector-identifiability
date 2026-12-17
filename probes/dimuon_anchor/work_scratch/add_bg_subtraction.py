"""Add sideband background subtraction to the mass panel.

The window contains a radiative tail and a combinatoric background; the simulator
produces the peak only. Comparing them directly understates the simulator. The
anchors themselves were measured after a quadratic sideband subtraction, so the
figure should use the same treatment.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_spectra_panels.py")
s = p.read_text(encoding="utf-8")

old = '''def three_panel(vd, vs, title, xlabel, lo, hi):'''
new = '''def subtract_background(counts, edges, lo, hi):
    """Quadratic sideband fit, subtracted bin by bin, in the anchor convention."""
    centre = 0.5 * (edges[:-1] + edges[1:])
    side = (centre < lo) | (centre > hi)
    if side.sum() < 8:
        return counts.astype(float)
    coef = np.polyfit(centre[side], counts[side], 2)
    return np.clip(counts - np.polyval(coef, centre), 0.0, None)


def three_panel(vd, vs, title, xlabel, lo, hi, sb=None):'''
assert old in s
s = s.replace(old, new, 1)

s = s.replace('''    hd, edges = np.histogram(vd, bins=BINS, range=(lo, hi))
    hs, _ = np.histogram(vs, bins=BINS, range=(lo, hi))''',
'''    hd, edges = np.histogram(vd, bins=BINS, range=(lo, hi))
    hs, _ = np.histogram(vs, bins=BINS, range=(lo, hi))
    if sb is not None:
        # subtract the background from the DATA only; the simulator has none
        hd = subtract_background(hd, edges, *sb)''')

s = s.replace('''        fig = three_panel(data[key], sim[key], f"$x$-space comparison: {key}",
                          label, lo, hi)''',
'''        sb = (M0 - 0.06, M0 + 0.06) if key == "m" else None
        fig = three_panel(data[key], sim[key], f"$x$-space comparison: {key}",
                          label, lo, hi, sb=sb)''')

s = s.replace('label="CMS data")', 'label="CMS data (sidebands subtracted)")')
p.write_text(s, encoding="utf-8", newline="\n")
print("sideband subtraction wired into the mass panel")
