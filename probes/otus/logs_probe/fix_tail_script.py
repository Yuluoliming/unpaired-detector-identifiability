from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_tail_test.py")
t = p.read_text(encoding="utf-8")
t = t.replace("""            masses = ladder.mass8(matrix.reshape(-1, 8)) if False else None
            # decode_with_sigma returns a mass matrix already, not four-vectors
            masses = np.asarray(matrix, dtype=np.float64).reshape(-1)""",
"""            # decode_with_sigma returns a mass matrix (n_events, draws)
            masses = np.asarray(matrix, dtype=np.float64).reshape(-1)""")
p.write_text(t, encoding="utf-8")
print("tail script cleaned")
