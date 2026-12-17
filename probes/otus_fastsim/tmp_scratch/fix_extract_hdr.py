
from pathlib import Path
e = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools/extract_paper_numbers.py")
s = e.read_text(encoding="utf-8")
idx = s.index('"""')
rest = s[idx + 3:]          # starts with "Extract every number ..." and ends with the closing quotes
shebang = '#!/usr/bin/env python3.10'
head = s[:idx]
note = "\n".join(line for line in head.splitlines() if line.strip() and not line.startswith("#!"))
new = shebang + '\n"""\n' + note.strip() + '\n\n' + rest
e.write_text(new, encoding="utf-8")
print(e.read_text(encoding="utf-8")[:900])
