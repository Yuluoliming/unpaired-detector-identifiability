from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")
t = t.replace('            "n_pairs": int(len(pairs_truth)) if samples else None,\n', '')
p.write_text(t, encoding="utf-8")
print("fixed")
