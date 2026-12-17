"""Common-cell protocol shared by every baseline in the release.

The paper compares the neural response with analytic baselines on the
intersection of the cells each method can cover.  In the archived protocol the
analytic family was fitted on 14 J/psi bins while the network used 12 of them, so
the comparison mixed two training sets.  This module defines the single common
protocol:

* J/psi training cells: the 12 cells with mean pT between 5 and 40 GeV and the
  four |eta| bins, i.e. (ieta, ipt) in COMMON_CELLS;
* all methods are fitted on exactly those cells;
* evaluation uses the 20 held-out slices of Table I (10 psi(2S) + 10
  Upsilon(1S));
* reconstructed kinematics are used for binning, matching the network.
"""
from __future__ import annotations

ETA_EDGES = (0.0, 0.6, 1.2, 1.8, 2.4)
PT_EDGES = (3.5, 5.0, 8.0, 15.0, 40.0, 200.0)

# 12 J/psi cells: pT indices 1, 2, 3 (5-8, 8-15, 15-40 GeV), all four |eta| bins.
COMMON_CELLS = (
    (0, 1), (0, 2), (0, 3),
    (1, 1), (1, 2), (1, 3),
    (2, 1), (2, 2), (2, 3),
    (3, 1), (3, 2), (3, 3),
)


def assert_common_cells(cells) -> None:
    """Raise if a fit is about to use any cell set other than COMMON_CELLS."""
    got = {(int(c[0]), int(c[1])) for c in cells}
    want = set(COMMON_CELLS)
    if got != want:
        missing = sorted(want - got)
        extra = sorted(got - want)
        raise AssertionError(
            "common-cell protocol violated: "
            f"missing={missing} extra={extra}; expected exactly {len(want)} cells"
        )
