from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_task_headroom.py")
t = p.read_text(encoding="utf-8")
t = t.replace('f"{rl_w1 * 1e3:.3f} MeV (gauge {rl_block[\'gauge\']:.3f})")',
              'f"{rl_w1 * 1e3:.3f} MeV (ratio to paired identity {rl_block[\'w1_over_paired_identity\']:.3f})")')
t = t.replace('"ensemble_gauge": mean_of(\n                    per_seed["ensemble"], ["posterior_sampling", "w1_over_paired_identity"]\n                ),',
              '"ensemble_gauge": mean_of(\n                    per_seed["ensemble"], ["posterior_sampling", "w1_over_paired_identity"]\n                ),')
t = t.replace('''        "replay-measured kernel; identity/floor/gauge per CLAUDE.md section 4"''',
              '''        "replay-measured kernel; mass references are same-estimator paired-identity W1s "
        "(the independent-sample floor exceeds the paired identity on this bench, so the "
        "CLAUDE section-4 gauge is recorded as not applicable)"''')
t = t.replace('''        "but its ensemble mass is also at the identity gauge - calibration is not resolution;"''',
              '''        "but its ensemble mass ratio to the paired identity is also ~1 - calibration is not "
        "resolution;"''')
t = t.replace('''        "of the identity-to-floor excess; its gauge is the headroom that a trained unfolding "''',
              '''        "of the paired-identity W1; that is the headroom a trained unfolding "''')
p.write_text(t, encoding="utf-8")
print("H1 fixed")
