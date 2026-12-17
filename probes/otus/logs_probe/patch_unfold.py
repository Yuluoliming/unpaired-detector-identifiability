from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_unfolding.py")
t = p.read_text(encoding="utf-8")
t = t.replace("    shift = centres[None, :] - centres[:, None]  # j - i distance",
              "    shift = centres[:, None] - centres[None, :]  # delta = m_reco(j) - m_truth(i)")
t = t.replace("def gaussian_width_from_density(density: np.ndarray, edges: np.ndarray) -> float:",
              "def gaussian_width_from_density(density: np.ndarray, edges: np.ndarray, window: float) -> float:")
t = t.replace("    keep = np.abs(centres - mode) <= 3.0 * KERNEL_HALF_RANGE[\"upsilon1s\"]",
              "    keep = np.abs(centres - mode) <= window")
t = t.replace("        unfolded_sigma = gaussian_width_from_density(unfolded, edges)",
              "        unfolded_sigma = gaussian_width_from_density(\n            unfolded, edges, 3.0 * KERNEL_HALF_RANGE[sample]\n        )")
p.write_text(t, encoding="utf-8")
print("patched unfolding script")
