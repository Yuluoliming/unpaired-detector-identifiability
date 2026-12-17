from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/cms_unfolding_prototype.py")
t = p.read_text(encoding="utf-8")
old = """            "sensitivity_iterations": sensitivity,
            "kernel_delta_mean_gev": float(np.mean(delta)),
            "kernel_delta_robust_half_width_gev": robust_half_width(delta),
        }"""
new = """            "sensitivity_iterations": sensitivity,
            "kernel_delta_mean_gev": float(np.mean(delta)),
            "kernel_delta_robust_half_width_gev": robust_half_width(delta),
            "figures": {
                "edges": edges.tolist(),
                "data_histogram": data.astype(int).tolist(),
                "truth_histogram": np.histogram(m_z, bins=edges)[0].astype(int).tolist(),
                "model_decoded_histogram": np.histogram(m_d, bins=edges)[0].astype(int).tolist(),
                "unfolded_density": unfolded.tolist(),
            },
        }"""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("C1 histograms added")
