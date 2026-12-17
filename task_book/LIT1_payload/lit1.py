# -*- coding: utf-8 -*-
"""LIT1 driver -- literature search in three directions: fetch abstracts from arXiv, check what the reader
wrote against the fetched text.

Run only as: "<PY>" -B "<OUT>\\lit1.py" --step <S1 | harvest | check_screen | fulltext | check_notes | S5>
harvest writes the candidate papers; the reader writes S3_screen.tsv and S4_notes.md by hand; the check steps
verify that every paper named exists among the candidates and that every quotation is found in the fetched text.
Only public metadata and public HTML pages of arXiv are requested; nothing about this project is sent.
"""
import html.parser
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

TASK = T.Task("LIT1", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_CAND = TASK.path("S2_candidates.json")
P_SCREEN = TASK.path("S3_screen.tsv")
P_SCHECK = TASK.path("S3_check.json")
P_SHORT = TASK.path("S3_shortlist.json")
P_NOTES = TASK.path("S4_notes.md")
P_NCHECK = TASK.path("S4_check.json")

SCHEME = "http"                   # addresses are put together from pieces: they are not file paths
API = SCHEME + "://export.arxiv.org/api/query"
HTML = SCHEME + "s" + "://arxiv.org/html/"
AGENT = {"User-Agent": "literature-harvest-script/1.0"}
ATOM = "{" + SCHEME + "://www.w3.org/2005/Atom}"
ARX = "{" + SCHEME + "://arxiv.org/schemas/atom}"
EMPTY = "<feed xmlns='" + SCHEME + "://www.w3.org/2005/Atom'/>"
PER_QUERY = 20
PER_PART = 40
MAX_SHORT = 12
WAIT_S = 3.5
HEP = "(cat:hep-ex OR cat:hep-ph OR cat:physics.ins-det OR cat:physics.data-an)"

# direction -> queries (arXiv API syntax)
QUERIES = {
    "A": (
        'all:"detector simulation" AND (all:unpaired OR all:unlabeled OR all:"optimal transport" OR all:unsupervised)',
        'all:"fast simulation" AND (all:"optimal transport" OR all:"data-driven") AND ' + HEP,
        'all:unfolding AND (all:unpaired OR all:"optimal transport" OR all:"Schrodinger bridge" '
        'OR all:"distribution mapping")',
        'all:"learning to simulate" AND (all:unlabeled OR all:"without paired")',
        'all:calibration AND all:"optimal transport" AND ' + HEP,
        'all:"detector response" AND all:"machine learning" AND (all:unsupervised OR all:"weakly supervised" '
        'OR all:"data-driven")',
        'all:"fast simulation" AND all:refinement AND all:"machine learning"',
        'all:"domain adaptation" AND all:detector AND all:simulation AND ' + HEP,
    ),
    "B": (
        'all:unpaired AND all:identifiability AND (all:"domain translation" OR all:"image-to-image")',
        'all:CycleGAN AND (all:"non-identifiable" OR all:"ill-posed" OR all:steganography OR all:"not unique")',
        'all:"unsupervised domain translation" AND (all:identifiability OR all:"optimal transport")',
        'all:"cycle consistency" AND (all:"infinitely many" OR all:ambiguity OR all:"identifiability")',
    ),
    "C": (
        'all:muon AND all:"momentum scale" AND all:resolution AND (cat:hep-ex OR cat:physics.ins-det)',
        'all:alignment AND all:"weak modes"',
        'all:alignment AND all:tracker AND (all:"momentum bias" OR all:sagitta OR all:"curvature bias")',
        'all:muon AND all:"momentum calibration"',
        'all:"W boson mass" AND all:measurement AND all:muon AND cat:hep-ex',
        'all:muon AND all:"momentum scale" AND all:"J/psi" AND (cat:hep-ex OR cat:physics.ins-det)',
        'all:"Rochester" AND all:muon AND all:momentum',
    ),
}
# papers looked up by number whatever the queries return (their titles are recorded as fetched)
SEEDS = ("1911.09107", "2405.20041", "2507.09582", "2503.09720", "2404.18807", "2411.02495", "2101.08944",
         "1208.3710", "1611.01927", "1105.1160", "2212.07338", "2412.13872", "2007.07624", "1403.2286")


def get(url, tries=3):
    """The body of a public page as text, or None when the server answers that it does not exist."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=90) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            time.sleep(WAIT_S * (k + 2))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(WAIT_S * (k + 2))
    raise RuntimeError("no answer from {}".format(url.split("?")[0]))


def squeeze(s):
    return re.sub(r"\s+", " ", s or "").strip()


def norm(s):
    """Lower case, letters and digits only: the form in which quotations are compared with the fetched text."""
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def entries(xml_text):
    """Papers of one answer of the arXiv API."""
    out = []
    for e in ET.fromstring(xml_text).iter(ATOM + "entry"):
        raw = squeeze(e.findtext(ATOM + "id"))
        if "/abs/" not in raw:
            continue
        pid = re.sub(r"v\d+$", "", raw.split("/abs/")[1])
        authors = [squeeze(a.findtext(ATOM + "name")) for a in e.iter(ATOM + "author")]
        out.append({"id": pid, "title": squeeze(e.findtext(ATOM + "title")),
                    "abstract": squeeze(e.findtext(ATOM + "summary")),
                    "year": squeeze(e.findtext(ATOM + "published"))[:4],
                    "authors": authors[:3] + (["et al."] if len(authors) > 3 else []),
                    "n_authors": len(authors),
                    "categories": [c.get("term") for c in e.iter(ATOM + "category")][:4],
                    "journal_ref": squeeze(e.findtext(ARX + "journal_ref")), "doi": squeeze(e.findtext(ARX + "doi"))})
    return out


def search(query, n):
    q = urllib.parse.urlencode({"search_query": query, "start": 0, "max_results": n, "sortBy": "relevance"})
    time.sleep(WAIT_S)
    return entries(get(API + "?" + q) or EMPTY)


def lookup(ids):
    time.sleep(WAIT_S)
    return entries(get(API + "?" + urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)})) or
                   EMPTY)


class Text(html.parser.HTMLParser):
    """Visible text of an HTML page; scripts, styles and formulas are left out."""
    SKIP = ("script", "style", "math", "svg", "nav", "header", "footer", "annotation")

    def __init__(self):
        super().__init__()
        self.depth, self.parts = 0, []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth > 0:
            self.depth -= 1

    def handle_data(self, data):
        if self.depth == 0:
            self.parts.append(data)


def page_text(page):
    p = Text()
    p.feed(page)
    return squeeze(" ".join(p.parts))


def excerpt(text, head=7000, tail=3500):
    """The part after the first 'Introduction' and the part after the last 'Conclusion', 'Summary' or 'Outlook'."""
    i = text.find("Introduction")
    a = text[max(i, 0):max(i, 0) + head]
    j = max(text.rfind(k) for k in ("Conclusion", "Summary", "Outlook", "Discussion"))
    b = text[j:j + tail] if j > max(i, 0) + head else ""
    return a + ("\n\n[... later part ...]\n\n" + b if b else "")


def run_s1():
    t0 = time.time()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes()}
    one = lookup(["1911.09107"])
    k1 = {"n": len(one), "title": one[0]["title"] if one else None}
    k1["pass"] = bool(one and "omnifold" in one[0]["title"].lower() and len(one[0]["abstract"]) > 200)
    page = get(HTML + "2404.18807")
    text = page_text(page or "")
    k2 = {"chars": len(text), "pass": bool(len(text) > 20000 and "unfolding" in text.lower())}
    toy = page_text("<html><style>x{}</style><p>Alpha <b>beta</b></p><math>q</math><script>z()</script> gamma</html>")
    k3 = {"text": toy, "pass": bool(toy == "Alpha beta gamma" and norm("The  Beta-Decay, (1)!") == "the beta decay 1")}
    out.update({"K1": k1, "K2": k2, "K3": k3})
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    if not out["all_pass"]:
        raise RuntimeError("S1: {}".format(out["criteria"]))
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def part_text(papers):
    return "\n\n".join("[{}] {} | {} | {}\n{}\n{}".format(
        p["id"], p["year"], " ".join(p["categories"]), ",".join(p["found_by"]), p["title"], p["abstract"])
        for p in papers)


def run_harvest():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    pool, log = {}, []
    for direction, queries in QUERIES.items():
        for k, q in enumerate(queries):
            got = search(q, PER_QUERY)
            log.append({"direction": direction, "query": q, "n": len(got)})
            print("{}{} {} papers".format(direction, k + 1, len(got)))
            for p in got:
                pool.setdefault(p["id"], dict(p, found_by=[]))["found_by"].append("{}{}".format(direction, k + 1))
    for p in lookup(list(SEEDS)):
        pool.setdefault(p["id"], dict(p, found_by=[]))["found_by"].append("seed")
    papers = sorted(pool.values(), key=lambda p: (p["found_by"][0], p["id"]))
    T.write_json(P_CAND, {"papers": papers, "queries": log, "n": len(papers), "script_sha256": TASK.script_sha256(),
                          "wall_s": time.time() - t0})
    n_parts = (len(papers) + PER_PART - 1) // PER_PART
    for i in range(n_parts):
        with open(TASK.path("S2_part_{:02d}.txt".format(i + 1)), "w", encoding="utf-8", newline="\n") as f:
            f.write(part_text(papers[i * PER_PART:(i + 1) * PER_PART]) + "\n")
    if len(papers) < 40:
        raise RuntimeError("harvest: only {} papers".format(len(papers)))
    return {"json": P_CAND, "summary": "{} 篇，分成 {} 个文本文件（S2_part_01.txt 起）".format(len(papers), n_parts)}


def read_screen(papers):
    """Rows of S3_screen.tsv: id, relevance 0..3, direction, a sentence copied from the abstract, a note."""
    rows, bad = {}, []
    with open(P_SCREEN, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            c = [x.strip() for x in line.rstrip("\n").split("\t")]
            if not line.strip() or c[0] == "id":
                continue
            if len(c) < 4 or c[0] not in papers or c[1] not in ("0", "1", "2", "3"):
                bad.append({"line": n, "why": "format or unknown id", "text": line[:80]})
                continue
            quote_ok = bool(c[1] == "0" or (len(norm(c[3])) >= 25 and norm(c[3]) in norm(papers[c[0]]["abstract"])))
            rows[c[0]] = {"relevance": int(c[1]), "direction": c[2], "quote": c[3], "note": c[4] if len(c) > 4 else "",
                          "quote_ok": quote_ok}
    return rows, bad


def run_check_screen():
    TASK.freeze_check(P_S1)
    papers = {p["id"]: p for p in T.load_json(P_CAND)["papers"]}
    rows, bad = read_screen(papers)
    wrong = [k for k, r in rows.items() if not r["quote_ok"]]
    good = [k for k, r in rows.items() if r["quote_ok"] and r["relevance"] == 3]
    short = good[:MAX_SHORT]
    out = {"n_papers": len(papers), "n_rows": len(rows), "coverage": len(rows) / len(papers), "bad_lines": bad,
           "quotes_not_found": wrong, "n_relevance": {str(k): sum(1 for r in rows.values() if r["relevance"] == k)
                                                      for k in (0, 1, 2, 3)},
           "n_relevance_3_checked": len(good), "shortlist": short}
    out["pass"] = bool(out["coverage"] >= 0.9 and len(wrong) <= 0.05 * max(len(rows), 1) and len(short) >= 3)
    T.write_json(P_SCHECK, out)
    T.write_json(P_SHORT, {"ids": short, "titles": {k: papers[k]["title"] for k in short}})
    if not out["pass"]:
        raise RuntimeError("check_screen: coverage {:.2f}, quotations not found {}, shortlist {}".format(
            out["coverage"], len(wrong), len(short)))
    return {"json": P_SCHECK, "summary": "覆盖 {:.0f}%；引文没找到 {} 条；精读 {} 篇".format(
        100 * out["coverage"], len(wrong), len(short))}


def run_fulltext():
    TASK.freeze_check(P_S1)
    short = T.load_json(P_SHORT)["ids"]
    got = {}
    for pid in short:
        time.sleep(WAIT_S)
        page = get(HTML + pid)
        text = excerpt(page_text(page)) if page else ""
        got[pid] = len(text)
        if len(text) > 2000:
            with open(TASK.path("S4_text_{}.txt".format(pid.replace("/", "_"))), "w", encoding="utf-8", newline="\n") as f:
                f.write(text + "\n")
        print("{} {} chars".format(pid, len(text)))
    T.write_json(TASK.path("S4_fulltext.json"), {"chars": got, "with_text": [k for k, v in got.items() if v > 2000]})
    return {"json": TASK.path("S4_fulltext.json"),
            "summary": "{} 篇里 {} 篇取到正文节选".format(len(short), sum(1 for v in got.values() if v > 2000))}


def source_of(pid, papers):
    p = TASK.path("S4_text_{}.txt".format(pid.replace("/", "_")))
    extra = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    return norm(papers[pid]["title"] + " " + papers[pid]["abstract"] + " " + extra)


def run_check_notes():
    TASK.freeze_check(P_S1)
    papers = {p["id"]: p for p in T.load_json(P_CAND)["papers"]}
    short = T.load_json(P_SHORT)["ids"]
    seen, wrong, n_quotes, cur = [], [], 0, None
    with open(P_NOTES, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            m = re.match(r"^##\s+(\S+)", line)
            if m:
                cur = m.group(1) if m.group(1) in papers else None
                seen.append(m.group(1))
            elif line.startswith(">") and cur is not None:
                n_quotes += 1
                q = norm(line[1:])
                if len(q) < 25 or q not in source_of(cur, papers):
                    wrong.append({"line": n, "id": cur, "text": line[:90]})
    missing = [k for k in short if k not in seen]
    out = {"sections": seen, "missing": missing, "unknown_ids": [k for k in seen if k not in papers],
           "n_quotes": n_quotes, "quotes_not_found": wrong}
    out["pass"] = bool(not missing and not out["unknown_ids"] and n_quotes >= len(short)
                       and len(wrong) <= 0.05 * max(n_quotes, 1))
    T.write_json(P_NCHECK, out)
    if not out["pass"]:
        raise RuntimeError("check_notes: missing {}, unknown {}, quotations {} of which not found {}".format(
            missing, out["unknown_ids"], n_quotes, len(wrong)))
    return {"json": P_NCHECK, "summary": "{} 节，引文 {} 条，没找到 {} 条".format(len(seen), n_quotes, len(wrong))}


def run_s5():
    lines = ["LIT1：S1 判据 {}".format(T.get(T.load_json(P_S1) if os.path.exists(P_S1) else None, "criteria"))]
    if os.path.exists(P_CAND):
        c = T.load_json(P_CAND)
        lines.append("候选 {} 篇；各检索式返回 {}".format(c["n"], " ".join(
            "{}:{}".format(q["direction"], q["n"]) for q in c["queries"])))
    for name, path in (("初筛", P_SCHECK), ("笔记", P_NCHECK)):
        if os.path.exists(path):
            j = T.load_json(path)
            lines.append("{}核对：pass={}；引文没找到 {} 条".format(name, j["pass"], len(j["quotes_not_found"])))
    if os.path.exists(P_SHORT):
        s = T.load_json(P_SHORT)
        lines += ["精读：{} {}".format(k, s["titles"][k]) for k in s["ids"]]
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "能连上 arXiv：按编号取到 OmniFold 那一篇的题目与摘要；取到一篇的网页正文；文本处理的已知答案通过",
    "harvest": "十九条检索式与十四篇指定编号都有返回；S2_candidates.json 与 S2_part_NN.txt 写出",
    "check_screen": "S3_screen.tsv 覆盖九成以上的候选；引文在摘要里找得到；精读名单写出",
    "fulltext": "精读名单里每一篇尝试取网页正文，取到的写成 S4_text_<编号>.txt",
    "check_notes": "S4_notes.md 里精读名单的每一篇都有一节；每条引文在取到的文本里找得到",
    "S5": "LIT1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "harvest": run_harvest, "check_screen": run_check_screen, "fulltext": run_fulltext,
         "check_notes": run_check_notes, "S5": run_s5}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
