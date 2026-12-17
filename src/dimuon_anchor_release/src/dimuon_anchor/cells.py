"""Cell and cell-set definitions used by the paper tables.

A cell is one bin of the mean single-muon kinematics.  The grid has four
absolute-eta bins and five mean-pT bins; a slice is one cell in one resonance
window.  The sets below are the definitions printed in Table IV.
"""
from __future__ import annotations

ETA_EDGES = (0.0, 0.6, 1.2, 1.8, 2.4)
PT_EDGES = (3.5, 5.0, 8.0, 15.0, 40.0, 200.0)
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1

# The four 3.5--40 GeV pT bins (indices 0..3) times all eta bins.
JPSI_CLOSURE_CELLS = frozenset(
    (ie, ip) for ie in range(N_ETA) for ip in range(4))
# The 12 training cells: 5--40 GeV (indices 1..3) times all eta bins.
TRAINING_CELLS = frozenset(
    (ie, ip) for ie in range(N_ETA) for ip in (1, 2, 3))
# The held-out closure cells shared by the two heavy resonances.
HELD_OUT_CLOSURE_CELLS = frozenset(
    [(ie, ip) for ie in range(3) for ip in (1, 2, 3)] + [(3, 2)])
# In-domain benchmark: the training cells plus the two lowest-pT cells with
# |eta| > 1.2.
IN_DOMAIN_BENCHMARK_CELLS = frozenset(TRAINING_CELLS | {(2, 0), (3, 0)})
# Gaussianity set: the training cells plus the 0.6 < |eta| < 1.2, 3.5--5 GeV cell.
GAUSSIANITY_CELLS = frozenset(TRAINING_CELLS | {(1, 0)})


def _index(edges, value: float) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i
    raise ValueError("value %r outside bin edges %r" % (value, edges))


def cell_of(abseta, apt) -> tuple[int, int]:
    """Return (ieta, ipt) for a slice's mean-|eta| and mean-pT bounds."""
    eta_mid = 0.5 * (float(abseta[0]) + float(abseta[1]))
    pt_mid = 0.5 * (float(apt[0]) + float(apt[1]))
    return _index(ETA_EDGES, eta_mid), _index(PT_EDGES, pt_mid)


def grid_cells() -> frozenset[tuple[int, int]]:
    return frozenset((ie, ip) for ie in range(N_ETA) for ip in range(N_PT))


def usable_cells(summary: dict) -> frozenset[tuple[int, int]]:
    """Cells whose J/psi slice the anchor fit marks usable."""
    out = set()
    for slice_ in summary["regions"]["jpsi"]["slices"]:
        if slice_.get("usable"):
            out.add(cell_of(slice_["abseta"], slice_["apt"]))
    return frozenset(out)


def cell_sets(summary: dict) -> dict[str, frozenset[tuple[int, int]]]:
    """The six cell-based sets of Table IV."""
    return {
        "grid": grid_cells(),
        "usable_anchors": usable_cells(summary),
        "training": TRAINING_CELLS,
        "jpsi_closure": JPSI_CLOSURE_CELLS,
        "indomain_benchmark": IN_DOMAIN_BENCHMARK_CELLS,
        "gaussianity": GAUSSIANITY_CELLS,
    }


def closure_slices(summary: dict) -> frozenset[tuple[str, int, int]]:
    """The 36 closure slices: 16 J/psi plus 10 psi(2S) plus 10 Upsilon(1S)."""
    out = set()
    for region, cells in (("jpsi", cell_sets(summary)["jpsi_closure"]),
                          ("psi2s", HELD_OUT_CLOSURE_CELLS),
                          ("ups1s", HELD_OUT_CLOSURE_CELLS)):
        out.update((region, ie, ip) for ie, ip in cells)
    return frozenset(out)


def heldout_benchmark_slices(summary: dict) -> frozenset[tuple[str, int, int]]:
    """The 20 held-out benchmark slices: 10 psi(2S) plus 10 Upsilon(1S)."""
    return frozenset(s for s in closure_slices(summary) if s[0] != "jpsi")
