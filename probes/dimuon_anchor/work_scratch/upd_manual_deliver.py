import pathlib
p = pathlib.Path("MANUAL.md")
s = p.read_text(encoding="utf-8")
anchor = "## 12. Z 在本项目中的定位（结论）"
add = """## 11c. 交付物（投稿/精读用）

| 文件 | 作用 |
| --- | --- |
| `PROTOCOL.md` | **冻结协议**：冻结了什么、什么是在看到结果之后才定的、验收判据、已知偏离 |
| `MANIFEST.sha256` / `MANIFEST.json` | **33 个制品的 SHA256 + 字节数 + 被论文哪一节消费** |
| `reproduce.sh` | 一键复现，八阶段，缺输入就 loud-fail（不再静默跳过） |
| `code/audit_paper_numbers.py` | **26 个关键数字逐个对账**，当前 **26/26 逐字一致** |
| `results/ml/seed_scatter.json` | 三种子散布：通过数 22 / 19 / 20，逐格中位 3.0% |

**精读顺序建议**：`PROTOCOL.md` → 论文 §2.6（仪器） → §2.15（标度律） → §2.22（否定结果） → `MANIFEST.sha256` 抽查三个制品 → `reproduce.sh` 任选一个阶段重跑。

""" + anchor
assert anchor in s
s = s.replace(anchor, add, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("MANUAL updated with the delivery section")
