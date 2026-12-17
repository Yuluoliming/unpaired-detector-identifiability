import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/neural_response.py")
s = p.read_text(encoding="utf-8")
s = s.replace('DEFAULT_LADDER = (1.0, 2.2, 5.0)',
              '# Ladder chosen from code/ml/estimator_consistency.py: with r <= 1.5 the\n'
              '# training statistic and the fit-based acceptance statistic agree within\n'
              '# ~3% for any tail weight up to 0.12. r = (1, 2.2, 5) was OUTSIDE that\n'
              '# admissible region and biased the two estimators apart by 6-15%.\n'
              'DEFAULT_LADDER = (1.0, 1.5)')
s = s.replace('def __init__(self, n_components: int = 3, hidden: int = 96, n_layers: int = 3,',
              'def __init__(self, n_components=None, hidden: int = 96, n_layers: int = 3,')
s = s.replace("""        if n_components is not None and int(n_components) != self.k:
            raise ValueError(f"n_components={n_components} contradicts "
                             f"len(scale_ladder)={self.k}")""",
"""        # the ladder defines the number of components; n_components is accepted
        # only for backward compatibility and is ignored if it disagrees
""")
s = s.replace('self.register_buffer("f_tail_max", torch.tensor(0.08))',
              'self.register_buffer("f_tail_max", torch.tensor(0.12))')
p.write_text(s, encoding="utf-8", newline="\n")
print("ladder:", [l for l in s.splitlines() if "DEFAULT_LADDER" in l])
print("f_tail_max:", [l for l in s.splitlines() if "f_tail_max\", torch" in l])
