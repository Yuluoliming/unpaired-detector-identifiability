# -*- coding: utf-8 -*-
"""Merge the four L4 scoring slices into lit/catalog.csv and report the distribution."""
import csv, json, os, sys
from collections import Counter, defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)

pool = json.load(open(R("lit", "raw", "candid_pool.json"), encoding="utf-8"))
meta = {r["pid"]: r for r in pool}
ALLOWED_NEED = {"配对", "无配对", "二者都用", "不涉及"}
ALLOWED_OBJ = {"μ", "径迹", "电子或光子", "喷注", "量能器", "事件级", "通用"}
TOPICS = {"C1", "C2", "C3", "C4", "C5", "C6", "C7"}
FIELDS = ["pid", "title", "first_author", "year", "venue", "category", "topics",
          "relevance", "conclusion", "data_need", "object", "code_public"]

rows, problems = [], []
for n in range(1, 5):
    p = R("lit", "raw", "l4_out%d.csv" % n)
    if not os.path.exists(p):
        print("MISSING", p); continue
    with open(p, encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            if not row.get("pid"): continue
            pid = row["pid"].strip()
            rows.append(row)
            if pid not in meta: problems.append((p, i, "unknown pid " + pid))
            try: rel = int(str(row["relevance"]).strip())
            except Exception: rel = -1
            if rel not in (0, 1, 2, 3): problems.append((p, i, "bad relevance %r" % row["relevance"]))
            if str(row["data_need"]).strip() not in ALLOWED_NEED:
                problems.append((p, i, "bad data_need %r" % row["data_need"]))
            bad_obj = [o for o in str(row["object"]).replace("，", ",").split(",") if o.strip() and o.strip() not in ALLOWED_OBJ]
            if bad_obj: problems.append((p, i, "bad object %r" % bad_obj))
            bad_top = [t for t in str(row["topics"]).split(",") if t.strip() and t.strip() not in TOPICS]
            if bad_top: problems.append((p, i, "bad topics %r" % bad_top))
            if not str(row["conclusion"]).strip(): problems.append((p, i, "empty conclusion"))

pids = [r["pid"] for r in rows]
dups = [k for k, v in Counter(pids).items() if v > 1]
print("rows:", len(rows), "unique pids:", len(set(pids)), "dups:", dups[:10])
print("missing pids:", [p for p in sorted(meta) if p not in set(pids)][:20])
print("problems:", len(problems))
for x in problems[:20]: print("  ", x)

rel_hist = Counter(int(str(r["relevance"]).strip()) for r in rows if str(r["relevance"]).strip().isdigit())
print("relevance hist:", dict(sorted(rel_hist.items())))
top_hist = Counter()
for r in rows:
    for t in str(r["topics"]).split(","):
        if t.strip(): top_hist[t.strip()] += 1
print("topic hist:", dict(sorted(top_hist.items())))

if "--write" in sys.argv and not dups and not problems:
    rows.sort(key=lambda r: r["pid"])
    out = R("lit", "catalog.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["编号", "标题", "第一作者", "年份", "期刊或会议", "类别", "所属主题",
                    "相关度", "一句话结论", "数据需求", "对象", "是否公开代码", "arXiv"])
        for r in rows:
            pid = r["pid"]
            w.writerow([pid, r["title"].strip(), r["first_author"].strip(), r["year"].strip(),
                        r["venue"].strip(), r["category"].strip(), r["topics"].strip(),
                        int(str(r["relevance"]).strip()), r["conclusion"].strip(),
                        r["data_need"].strip(), r["object"].strip(), r["code_public"].strip(),
                        meta[pid]["arxiv_id"]])
    print("wrote", out)
else:
    print("not written (need --write and zero problems)")
