from pathlib import Path
p = Path("README.md")
t = p.read_text(encoding="utf-8")
old = "当前 CMS 研究进展请先读：[项目进度审计（2026-10-15）](docs/progress_audit_2026-10-15.md) 与 `memory.md` 第 1 节；早期总览见 [做了什么、证实了什么、接下来做什么](docs/PROJECT_STATUS.md)（2026-10-06）。下文保留原始 OTUS 项目介绍。"
new = "当前 CMS 研究进展请先读：[已知响应基准结果（2026-10-17）](docs/known_k_information_2026-10-17.md)、[项目进度审计（2026-10-15）](docs/progress_audit_2026-10-15.md) 与 `memory.md` 第 1 节；早期总览见 [做了什么、证实了什么、接下来做什么](docs/PROJECT_STATUS.md)（2026-10-06）。下文保留原始 OTUS 项目介绍。"
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("README pointer updated")
