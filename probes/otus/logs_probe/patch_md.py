from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_bayes_reference.py")
text = p.read_text(encoding="utf-8")
text = text.replace("block['reference']['reference_error']", "block['reference']['linear_reference_error']")
p.write_text(text, encoding="utf-8")
print("patched")
