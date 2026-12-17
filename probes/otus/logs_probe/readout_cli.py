import re
from pathlib import Path
text = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/seed_robustness/seed_readout.py").read_text(encoding="utf-8")
start = text.index("parser = argparse.ArgumentParser")
end = text.index("args = parser.parse_args")
print(text[start:end])
