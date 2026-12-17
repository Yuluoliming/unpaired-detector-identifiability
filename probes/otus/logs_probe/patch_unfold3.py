from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_unfolding.py")
t = p.read_text(encoding="utf-8")
t = t.replace("    kernel_density = counts / max(counts.sum(), 1.0)",
              "    kernel_density = counts / max(counts.sum(), 1.0)\n    delta_centres = 0.5 * (delta_edges[:-1] + delta_edges[1:])")
t = t.replace("        shift.ravel(), delta_edges, kernel_density, left=0.0, right=0.0",
              "        shift.ravel(), delta_centres, kernel_density, left=0.0, right=0.0")
p.write_text(t, encoding="utf-8")
print("patched")
