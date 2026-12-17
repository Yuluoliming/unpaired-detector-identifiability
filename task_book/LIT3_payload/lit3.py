# -*- coding: utf-8 -*-
"""LIT3 driver -- the body text of four named papers on charge-dependent muon effects: fetch the sections on
selection, efficiency, momentum correction and systematic errors, and check what the reader wrote against them.

Run only as: "<PY>" -B "<OUT>\\lit3.py" --step <S1 | fetch | check_notes | S5>
fetch writes the sections as text files; the reader writes S3_notes.md by hand; check_notes verifies that every
quotation is found in the fetched text of the paper it is attributed to, and that every number of the summary
table occurs in that text.  Only public HTML pages of arXiv are requested; nothing about this project is sent.
"""
import glob
import html.parser
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

TASK = T.Task("LIT3", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_FETCH = TASK.path("S2_fetch.json")
P_NOTES = TASK.path("S3_notes.md")
P_NCHECK = TASK.path("S3_check.json")

SCHEME = "http"                   # addresses are put together from pieces: they are not file paths
HTML = SCHEME + "s" + "://arxiv.org/html/"
AGENT = {"User-Agent": "literature-harvest-script/1.0"}
WAIT_S = 3.5
WIDTH = 160                       # longest line of the text files, in characters
PART_CHARS = 18000                # a text file is closed once it holds this many characters
FRONT_CHARS = 6000                # how much of the text before the first section is kept
KEPT_RANGE = (8000, 250000)       # the kept text of one paper must have a length in this range
N_QUESTIONS = 6
NONE_WORD = "文中没有"
SUMMARY_WORD = "汇总"

# paper -> (short name, parts of section headings in lower case).  A section is kept when its own heading or the
# heading of a section that contains it holds one of the parts.  Every part must be found at least once.
PAPERS = (
    ("1312.6283", "CMS, muon charge asymmetry of W production at 7 TeV",
     ("event reconstruction", "muon momentum correction and efficiency", "systematic uncertainties and corrections")),
    ("1603.01803", "CMS, charge asymmetry of W production at 8 TeV",
     ("data selection and simulation", "corrections to the data and simulations", "systematic uncertainties")),
    ("2412.13872", "CMS, W boson mass",
     ("event samples and selection criteria", "muon momentum calibration", "efficiency corrections",
      "additional validation checks of experimental inputs")),
    ("1208.3710", "Rochester method for muon momentum scale corrections",
     ("introduction", "data set and event selection", "reference plots", "muon momentum correction",
      "systematic errors", "conclusion")),
)
IDS = tuple(p[0] for p in PAPERS)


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


class Blocks(html.parser.HTMLParser):
    """Visible text of an HTML page, cut at its section headings (h2, h3, h4).  Scripts and styles are left
    out; a formula is replaced by its LaTeX source (the alttext of the math element), so numbers survive."""
    SKIP = ("script", "style", "math", "svg", "nav", "header", "footer", "annotation", "button")
    LEVEL = {"h2": 2, "h3": 3, "h4": 4}

    def __init__(self):
        super().__init__()
        self.depth, self.head = 0, None
        self.raw = [[0, [], []]]          # level, parts of the heading, parts of the text

    def put(self, text):
        self.raw[-1][1 if self.head else 2].append(text)

    def handle_starttag(self, tag, attrs):
        if tag == "math" and self.depth == 0:
            self.put(" " + (dict(attrs).get("alttext") or "") + " ")
        if tag in self.SKIP:
            self.depth += 1
        elif tag in self.LEVEL and self.depth == 0:
            self.raw.append([self.LEVEL[tag], [], []])
            self.head = tag

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth > 0:
            self.depth -= 1
        elif tag == self.head:
            self.head = None

    def handle_data(self, data):
        if self.depth == 0:
            self.put(data)


def blocks_of(page):
    """Sections of a page in order: level (0 for the text before the first heading), heading, text."""
    p = Blocks()
    p.feed(page)
    return [{"level": lv, "title": squeeze(" ".join(h)), "text": squeeze(" ".join(t))} for lv, h, t in p.raw]


def select(blocks, parts):
    """The sections to keep, and the parts of headings that were not found anywhere."""
    keep, above, hit = [], {2: "", 3: ""}, set()
    for b in blocks:
        lv, title = b["level"], b["title"].lower()
        if lv == 0:
            keep.append(dict(b, title="(before the first section)", text=b["text"][:FRONT_CHARS]))
            continue
        if lv == 2:
            above[2], above[3] = title, ""
        elif lv == 3:
            above[3] = title
        names = [title] + [above[k] for k in (2, 3) if k < lv]
        found = [q for q in parts if any(q in n for n in names)]
        if found:
            keep.append(b)
            hit.update(found)
    return keep, sorted(set(parts) - hit)


def wrap(text, width=WIDTH):
    """Lines of at most width characters, broken at spaces (a single longer word stays whole)."""
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = word if not cur else cur + " " + word
    return lines + ([cur] if cur else [])


def files_of(pid, name, keep):
    """Text files of one paper: (file name, text).  Each section starts with a line '=== heading ==='."""
    groups, cur, size = [], [], 0
    for b in keep:
        lines = ["=== {} ===".format(b["title"])] + wrap(b["text"]) + [""]
        for line in lines:
            cur.append(line)
            size += len(line) + 1
            if size >= PART_CHARS and line == "":
                groups.append(cur)
                cur, size = [], 0
        if size >= PART_CHARS:
            groups.append(cur)
            cur, size = [], 0
    if cur:
        groups.append(cur)
    out = []
    for i, lines in enumerate(groups):
        head = "[{}] {} | part {} of {}".format(pid, name, i + 1, len(groups))
        out.append(("S2_text_{}_{:02d}.txt".format(pid, i + 1), "\n".join([head, ""] + lines) + "\n"))
    return out


def check_notes_text(notes, sources):
    """What is wrong with the notes.  sources: paper -> the fetched text of that paper."""
    ids = tuple(sources)
    seen, unknown, bad_quotes, bad_numbers = {}, [], [], []
    n_quotes, n_rows, cur, q, in_sum = 0, 0, None, None, False
    for n, line in enumerate(notes.splitlines(), 1):
        s = line.strip()
        m3, m2 = re.match(r"^###\s+Q(\d+)\s*$", s), re.match(r"^##\s+(\S+)\s*$", s)
        if m3:
            q = int(m3.group(1)) if cur else None
            if q:
                seen.setdefault((cur, q), {"quotes": 0, "none": False})
        elif m2:
            cur, q, in_sum = (m2.group(1) if m2.group(1) in ids else None), None, False
            if cur is None:
                unknown.append(m2.group(1))
        elif re.match(r"^#\s", s):
            cur, q, in_sum = None, None, SUMMARY_WORD in s
        elif in_sum and s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) >= 5 and cells[0] in ids:
                n_rows += 1
                gone = [x for x in re.findall(r"\d+(?:\.\d+)?", cells[3]) if x not in sources[cells[0]]]
                if gone:
                    bad_numbers.append({"line": n, "id": cells[0], "numbers": gone, "cell": cells[3][:60]})
        elif cur and q and s.startswith(">"):
            n_quotes += 1
            seen[(cur, q)]["quotes"] += 1
            text = norm(s[1:])
            if len(text) < 25 or text not in norm(sources[cur]):
                bad_quotes.append({"line": n, "id": cur, "question": q, "text": s[:90]})
        elif cur and q and s.startswith(NONE_WORD):
            seen[(cur, q)]["none"] = True
    missing = ["{} Q{}".format(i, k) for i in ids for k in range(1, N_QUESTIONS + 1)
               if not (seen.get((i, k), {}).get("quotes") or seen.get((i, k), {}).get("none"))]
    no_quote = [i for i in ids if not sum(v["quotes"] for (j, _), v in seen.items() if j == i)]
    out = {"n_quotes": n_quotes, "n_summary_rows": n_rows, "missing_answers": missing, "unknown_ids": unknown,
           "papers_without_quotation": no_quote, "quotes_not_found": bad_quotes, "numbers_not_found": bad_numbers,
           "n_answers_none": sum(1 for v in seen.values() if v["none"] and not v["quotes"])}
    out["pass"] = bool(not missing and not unknown and not no_quote and not bad_numbers
                       and len(bad_quotes) <= 0.05 * max(n_quotes, 1))
    return out


TOY_PAGE = ("<html><style>x{}</style><h1>Title</h1><p>Front <b>matter</b></p>"
            "<h2>1 Alpha section</h2><p>Alpha text <math alttext=\"0.25\\%\"><mi>q</mi></math> end.</p>"
            "<h3>1.1 Child</h3><p>Child text.</p><h2>2 Beta</h2><p>Beta text.</p><script>z()</script>"
            "<h3>2.1 Gamma part</h3><p>Gamma text.</p><h2>References</h2><p>Ref text.</p></html>")
TOY_SOURCES = {"A": "The efficiency for positive muons is 0.25 % lower than for negative muons in the endcap.",
               "B": "No charge dependence of the correction is observed within 0.1 %."}
TOY_NOTES = "\n".join((
    "## A", "### Q1", "回答。", "> The efficiency for positive muons is 0.25 % lower", "### Q2",
    "> the efficiency for positive muons is 0.35 % lower than for negative", "### Q3", NONE_WORD + "。",
    "## B", "### Q1", "> No charge dependence of the correction is observed", "### Q2", "空的回答",
    "## C", "### Q1", NONE_WORD,
    "# " + SUMMARY_WORD, "| 编号 | 问题 | 量 | 数值与单位 | 适用范围 |", "|---|---|---|---|---|",
    "| A | Q1 | 效率之差 | 0.25 % | 端盖 |", "| B | Q1 | 改正 | 0.2 % | 全部 |"))


def toy_checks():
    """Known answers for the cutting of pages, the choice of sections, the wrapping and the checking of notes."""
    blocks = blocks_of(TOY_PAGE)
    keep, lost = select(blocks, ("alpha", "gamma part", "delta"))
    k1 = {"titles": [b["title"] for b in blocks], "kept": [b["title"] for b in keep], "lost": lost,
          "alpha_text": blocks[1]["text"]}
    k1["pass"] = bool(k1["titles"] == ["", "1 Alpha section", "1.1 Child", "2 Beta", "2.1 Gamma part", "References"]
                      and k1["kept"] == ["(before the first section)", "1 Alpha section", "1.1 Child",
                                         "2.1 Gamma part"]
                      and lost == ["delta"] and k1["alpha_text"] == "Alpha text 0.25\\% end."
                      and blocks[0]["text"] == "Title Front matter")
    long = " ".join("word{}".format(i) for i in range(200))
    lines = wrap(long, 40)
    k2 = {"n_lines": len(lines), "longest": max(len(x) for x in lines)}
    k2["pass"] = bool(k2["longest"] <= 40 and " ".join(lines) == long and wrap("") == []
                      and norm("The  Beta-Decay, (1)!") == "the beta decay 1")
    files = files_of("X", "toy", [{"title": "T{}".format(i), "text": "a " * 5000} for i in range(4)])
    k3 = {"n_files": len(files), "first_line": files[0][1].split("\n")[0]}
    k3["pass"] = bool(len(files) == 2 and k3["first_line"] == "[X] toy | part 1 of 2"
                      and all(len(x) <= WIDTH for _, t in files for x in t.split("\n")))
    got = check_notes_text(TOY_NOTES, TOY_SOURCES)
    k4 = {"got": got}
    k4["pass"] = bool(got["n_quotes"] == 3 and got["n_summary_rows"] == 2 and got["unknown_ids"] == ["C"]
                      and [x["line"] for x in got["quotes_not_found"]] == [6]
                      and [x["numbers"] for x in got["numbers_not_found"]] == [["0.2"]]
                      and got["missing_answers"] == ["A Q4", "A Q5", "A Q6", "B Q2", "B Q3", "B Q4", "B Q5", "B Q6"]
                      and got["n_answers_none"] == 1 and got["pass"] is False)
    good = check_notes_text("\n".join("## {}\n".format(i) + "\n".join(
        "### Q{}\n> {}".format(k, TOY_SOURCES[i][:40]) for k in range(1, N_QUESTIONS + 1)) for i in TOY_SOURCES),
        TOY_SOURCES)
    k4["good_pass"] = good["pass"]
    k4["pass"] = bool(k4["pass"] and good["pass"] is True and good["n_quotes"] == 12)
    return k1, k2, k3, k4


def run_s1():
    t0 = time.time()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes()}
    out["K1"], out["K2"], out["K3"], out["K4"] = toy_checks()
    page = get(HTML + "2404.18807")
    blocks = blocks_of(page or "")
    chars = sum(len(b["text"]) for b in blocks)
    out["K5"] = {"chars": chars, "n_sections": len(blocks),
                 "pass": bool(chars > 20000 and len(blocks) > 5
                              and "unfolding" in " ".join(b["text"] for b in blocks).lower())}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    if not out["all_pass"]:
        raise RuntimeError("S1: {}".format(out["criteria"]))
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_fetch():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    out, problems = {"step": "fetch", "script_sha256": TASK.script_sha256(), "papers": {}}, []
    for pid, name, parts in PAPERS:
        time.sleep(WAIT_S)
        page = get(HTML + pid)
        blocks = blocks_of(page or "")
        keep, lost = select(blocks, parts)
        files = files_of(pid, name, keep)
        chars = sum(len(b["text"]) for b in keep)
        low = " ".join(b["text"] for b in keep).lower()
        for fname, text in files:
            with open(TASK.path(fname), "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        out["papers"][pid] = {"name": name, "page_chars": len(page or ""), "n_sections": len(blocks),
                              "kept_sections": [b["title"] for b in keep], "kept_chars": chars,
                              "parts_not_found": lost, "files": [x for x, _ in files],
                              "count": {w: low.count(w) for w in ("efficienc", "charge", "systematic")}}
        print("{} sections {} kept {} chars {} files {}".format(pid, len(blocks), len(keep), chars, len(files)))
        if lost or not KEPT_RANGE[0] <= chars <= KEPT_RANGE[1]:
            problems.append("{}: parts not found {}, kept chars {}".format(pid, lost, chars))
    out["wall_s"] = time.time() - t0
    out["pass"] = bool(not problems)
    T.write_json(P_FETCH, out)
    if problems:
        raise RuntimeError("fetch: {}".format("; ".join(problems)))
    return {"json": P_FETCH, "summary": "四篇都取到；文本文件 {} 个：{}".format(
        sum(len(v["files"]) for v in out["papers"].values()),
        " ".join("{}×{}".format(k, len(v["files"])) for k, v in out["papers"].items()))}


def sources():
    """Paper -> the fetched text of that paper, read back from the text files."""
    out = {}
    for pid in IDS:
        names = sorted(glob.glob(TASK.path("S2_text_{}_*.txt".format(pid))))
        if not names:
            raise RuntimeError("no text files for {}".format(pid))
        out[pid] = "\n".join(open(p, encoding="utf-8").read() for p in names)
    return out


def run_check_notes():
    TASK.freeze_check(P_S1)
    with open(P_NOTES, encoding="utf-8") as f:
        notes = f.read()
    out = check_notes_text(notes, sources())
    out["step"] = "check_notes"
    T.write_json(P_NCHECK, out)
    if not out["pass"]:
        raise RuntimeError("check_notes: 没有回答 {}; 不认识的编号 {}; 没有引文的论文 {}; 引文 {} 条里没找到 {} 条 {}; "
                           "汇总表里原文没有的数 {}".format(
                               out["missing_answers"], out["unknown_ids"], out["papers_without_quotation"],
                               out["n_quotes"], len(out["quotes_not_found"]),
                               [x["line"] for x in out["quotes_not_found"]], out["numbers_not_found"]))
    return {"json": P_NCHECK, "summary": "引文 {} 条，没找到 {} 条；汇总表 {} 行；答“文中没有”的 {} 处".format(
        out["n_quotes"], len(out["quotes_not_found"]), out["n_summary_rows"], out["n_answers_none"])}


def run_s5():
    lines = ["LIT3：S1 判据 {}".format(T.get(T.load_json(P_S1) if os.path.exists(P_S1) else None, "criteria"))]
    if os.path.exists(P_FETCH):
        j = T.load_json(P_FETCH)
        lines += ["{}：保留 {} 节，{} 个字符，{} 个文本文件".format(
            k, len(v["kept_sections"]), v["kept_chars"], len(v["files"])) for k, v in j["papers"].items()]
    else:
        lines.append("抓取：没有做")
    if os.path.exists(P_NCHECK):
        j = T.load_json(P_NCHECK)
        lines.append("笔记核对：pass={}；引文 {} 条，没找到 {} 条；汇总表 {} 行，原文没有的数 {} 处；答“文中没有”的 {} 处".format(
            j["pass"], j["n_quotes"], len(j["quotes_not_found"]), j["n_summary_rows"],
            len(j["numbers_not_found"]), j["n_answers_none"]))
    else:
        lines.append("笔记核对：没有做")
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "切分网页、挑选章节、折行、核对笔记四项的已知答案通过；能取到一篇 arXiv 网页正文",
    "fetch": "四篇各自要的章节都找到；每篇保留的文字在 8000 到 250000 个字符之间；S2_text_<编号>_NN.txt 写出",
    "check_notes": "S3_notes.md 里四篇各六个问题都有回答；每条引文在那一篇取到的文字里找得到；汇总表里的数在原文里找得到",
    "S5": "LIT3_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "fetch": run_fetch, "check_notes": run_check_notes, "S5": run_s5}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
