import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/boost_roundtrip.py")
s = p.read_text(encoding="utf-8")
s = s.replace("""from otus_core import RESONANCES  # noqa: E402
from otus_core.physics import (  # noqa: E402
    kin_from_muons,
    lorentz_boost_dimuon,
    pair_observables,
)""",
"""from otus_core import (  # noqa: E402
    RESONANCES,
    kin_from_muons,
    lorentz_boost_dimuon,
)
from ml.fastsim import pair_observables  # noqa: E402""")
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("imports fixed")
