from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/task_headroom/RESULTS.md")
t = p.read_text(encoding="utf-8")
t = t.replace("| bands 0.62-0.74 / 0.90-0.98 / 0.9-1.1 | calibrated |",
              "| coverage bands 0.62-0.74 / 0.90-0.98; pull std unstable | coverage in band, calibration not certified |")
t = t.replace("* the amortised posterior is *calibrated* (coverage/pull inside the pre-declared bands) but its ensemble mass ratio to the paired identity is also ~1 - calibration is not resolution;",
              "* the amortised posterior's coverage lies inside the pre-declared bands, but its pull std is unstable across seeds (one coordinate collapses in some runs), so it is not certified as calibrated; its ensemble mass is *worse* than the paired identity - calibration is not resolution, and sampling the posterior does not recover the spectrum;")
p.write_text(t, encoding="utf-8")
print("H1 RESULTS.md corrected")
