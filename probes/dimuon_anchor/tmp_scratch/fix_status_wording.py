from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RELEASE_STATUS_2026-11-05.md")
s=p.read_text(encoding="utf-8")
s=s.replace("Patterns: otus_rebirth, AhrixMarin, C:\\\\, C:/", "Patterns: otus_rebirth, AhrixMarin, C:\\\\, C:/")
s=s.replace("Scope exception: 346 tmp/ (a) lines are not refactored", "Scope exception: 346 tmp/ (a) occurrences are not refactored")
p.write_text(s,encoding="utf-8")
print(len(s))
