from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_task_headroom.py")
t = p.read_text(encoding="utf-8")
t = t.replace('''            f"| bands 0.62-0.74 / 0.90-0.98 / 0.9-1.1 | calibrated |"''',
'''            f"| bands 0.62-0.74 / 0.90-0.98; pull_std unstable (collapsed coordinate) | "
            f"coverage in band, calibration not certified |"''')
t = t.replace('''        "* the amortised posterior is *calibrated* (coverage/pull inside the pre-declared bands) "
        "but its ensemble mass ratio to the paired identity is also ~1 - calibration is not "
        "resolution;",''',
'''        "* the amortised posterior's coverage lies inside the pre-declared bands, but the pull "
        "std is unstable across seeds (one coordinate collapses in some runs), so the posterior "
        "is not certified as calibrated; its ensemble mass is *worse* than the paired identity "
        "- calibration is not resolution, and sampling the posterior does not recover the "
        "spectrum;",''')
p.write_text(t, encoding="utf-8")
print("H1 markdown patched")
