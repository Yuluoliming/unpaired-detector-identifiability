
from pathlib import Path

e = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools/extract_paper_numbers.py")
s = e.read_text(encoding="utf-8")
assert "import os" not in s
s = s.replace("import json\nimport re", "import json\nimport os\nimport re", 1)
note = ('\n\nCopied from dimuon_anchor/code/tools/extract_paper_numbers.py\n'
 '  (C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/extract_paper_numbers.py)\n'
 '  source sha256: e427bed34e0988ffec06d8152bd1dee5b5e3bfe590d492c9b8b543c39310bff7\n'
 'Path handling is parameterised for this repository; the extraction logic is unchanged.')
idx = s.index('"""', 3)
s = s[:idx] + note + "\n" + s[idx:]
e.write_text(s, encoding="utf-8")
print(s[:1200])
