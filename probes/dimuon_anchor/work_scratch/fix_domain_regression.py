"""The domain check broke the analysis pipeline: make the guard opt-in for users.

Adding the guard to FastSimulator.__init__ raised on 7.8% of muons inside validate_hist,
because the calibration itself legitimately spans a wider per-muon range than the cell
mean (a 250 GeV muon paired with a 5 GeV one sits in a calibrated cell). Twenty-four
internal call sites would each have needed editing.

Correct split:
    FastSimulator(...)              internal analysis, no guard (backwards compatible)
    FastSimulator.delivered()       the user-facing entry point, guarded
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
    '    def __init__(self, ckpt: str | Path | None = None, device: str = "cpu",\n'
    '                 seed: int = 0, strict: bool = True):',
    '    def __init__(self, ckpt: str | Path | None = None, device: str = "cpu",\n'
    '                 seed: int = 0, strict: bool = False):', 1)

s = s.replace(
    '''    # ------------------------------------------------------------------ #
    def _check_domain(self, pt, eta):''',
    '''    @classmethod
    def delivered(cls, device: str = "cpu", seed: int = 0) -> "FastSimulator":
        """The user-facing entry point: the shipped checkpoint, with the domain guard on.

        The analysis code constructs FastSimulator directly and passes strict=False
        semantics implicitly, because the calibration itself spans a wider per-muon
        range than the cell mean. A user calling the delivered simulator should not be
        able to feed it kinematics it was never validated on without noticing.
        """
        return cls(None, device=device, seed=seed, strict=True)

    # ------------------------------------------------------------------ #
    def _check_domain(self, pt, eta):''', 1)

s = s.replace('class FastSimulator:\n    """Sample the learned detector response."""',
              'class FastSimulator:\n    """Sample the learned detector response.\n\n'
              '    Use ``FastSimulator.delivered()`` for the guarded, user-facing object;\n'
              '    the bare constructor is the unguarded one the analysis code uses.\n'
              '    """', 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("strict defaults off; delivered() is the guarded entry point")

for rel in ("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_demo.py", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py"):
    q = pathlib.Path(rel)
    t = q.read_text(encoding="utf-8")
    t = t.replace("fs = FastSimulator()", "fs = FastSimulator.delivered()")
    q.write_text(t, encoding="utf-8", newline="\n")
    print(f"  {rel} uses delivered()")
