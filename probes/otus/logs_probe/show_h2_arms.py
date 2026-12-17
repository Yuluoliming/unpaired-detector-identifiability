from pathlib import Path
t = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py").read_text(encoding="utf-8")
i = t.find("            arms: dict[str, nn.Module]")
j = t.find("            seed_reads = {}")
print(t[i:j])
