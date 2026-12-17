from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_unfolding.py")
t = p.read_text(encoding="utf-8")
t = t.replace("    counts = np.zeros(KERNEL_BINS[sample], dtype=np.float64)",
              "    counts = np.zeros(len(delta_edges) - 1, dtype=np.float64)")
p.write_text(t, encoding="utf-8")
print("patched")
