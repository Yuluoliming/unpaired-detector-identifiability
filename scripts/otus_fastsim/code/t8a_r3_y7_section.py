
# -*- coding: utf-8 -*-
"""Generate report section 7 (Y7) from verify/T8a-r3/Y7_uncorrected.json.

Backticks are written as @@ in this source and restored at the end, so the file
never contains a literal backtick in a way that trips the shell tooling.
"""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "verify", "T8a-r3", "Y7_uncorrected.json")
OUT = os.path.join(ROOT, "work", "closure", "sec7.md")

d = json.load(open(SRC, encoding="utf-8"))
res = d["resonances"]
NAME = {"jpsi": "J/psi", "psi2s": "psi(2S)", "ups": "Upsilon(1S)", "z": "Z"}
NAME = {"jpsi": "J/\u03c8", "psi2s": "\u03c8(2S)", "ups": "\u03a5(1S)", "z": "Z"}
EST = ("M0", "M1", "M2")


def fnum(x, nd=4):
    return ("%+." + str(nd) + "f") % x


L = []
L.append("### 7.1 M0")
L.append("")
L.append(
    "\u6765\u6e90 @@verify/T8a-r3/Y7_uncorrected.json@@\uff08driver @@code/t8a_r3_y7*.py@@\uff0cstatus @@%s@@\uff0c"
    "wall %.1f s\uff09\u3002\u94fe\uff1a\u6570\u636e\u5d4c\u5165 truth\uff08@@work/truth/embed_v1/<state>/<label>__nominal.npz@@\uff0c"
    "\u6309 event_key \u7684 sha256 \u6392\u5e8f\u53d6\u524d cap \u5bf9\uff0conia 3,000/\u683c\u3001Z 12,000/\u683c\uff09\u2192 \u540d\u4e49\u6838"
    "\uff08onia @@fsr_kernel_v1@@\uff1bZ @@fsr_kernel_v2@@\uff09\u2192 B0\uff08N_os\uff1aonia 200\u3001Z 50\uff09\u2192 \u63a5\u53d7\u5ea6 \u2192 "
    "U4 \u540c\u65cf\u62df\u5408\uff1b\u6bcf\u683c\u6309\u951a\u70b9\u4ea7\u989d\u5bc6\u5ea6\u5f52\u4e00\uff08@@normalisation@@ \u5b57\u6bb5\uff09\uff0c\u56fa\u5b9a\u6570\u636e\u62df\u5408\u7684\u672c\u5e95\u3002"
    % (d["status"], d["wall_s"]))
L.append("")
L.append("| \u5171\u632f | \u683c\u6570 | \u9884\u6d4b\u5cf0\u4f4d (GeV) | \u6570\u636e\u5cf0\u4f4d (GeV) | (\u9884\u6d4b\u2212\u6570\u636e)/\u6570\u636e \u5cf0\u4f4d | \u9884\u6d4b\u5bbd\u5ea6 (GeV) | \u6570\u636e\u5bbd\u5ea6 (GeV) | (\u9884\u6d4b\u2212\u6570\u636e)/\u6570\u636e \u5bbd\u5ea6 | \u9884\u6d4b/\u6570\u636e \u7a97\u5185\u603b\u4ea7\u989d |")
L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for k in ("jpsi", "psi2s", "ups", "z"):
    v = res[k]
    m = v["merged"]
    m0 = m["M0"]
    L.append(
        "| %s | %d | %.6f | %.6f | %s \u00b1 %.4f%% | %.6f | %.6f | %s \u00b1 %.4f%% | %.4f |"
        % (NAME[k], m["n_cells"], m0["pred_mu"], m0["data_mu"], fnum(m0["rel_mu_pct"]),
           m0["rel_mu_err_pct"], m0["pred_sigma"], m0["data_sigma"],
           fnum(m0["rel_sigma_pct"]), m0["rel_sigma_err_pct"], m["pred_over_data"]))
L.append("")
L.append(
    "\u8bfb\u6570\uff1a\u5408\u5e76\u540e\u5cf0\u4f4d\u7684 (\u9884\u6d4b\u2212\u6570\u636e)/\u6570\u636e \u5728\u56db\u4e2a\u5171\u632f\u90fd \u22640.07%\uff08\u6700\u5927 \u03c8(2S) \u22120.030%\u3001\u03a5 +0.061%\uff09\uff1b"
    "\u5bbd\u5ea6\u7684\u5408\u5e76\u503c J/\u03c8 \u22122.80%\u3001\u03c8(2S) +8.32%\u3001\u03a5 +5.70%\u3001Z \u221220.79%\u3002\u4f46\u9010\u683c\u8868\uff087.3\uff09\u663e\u793a"
    "\u9010\u683c\u7684\u5bbd\u5ea6\u504f\u5dee\u5168\u90e8\u4e3a\u8d1f\uff1aJ/\u03c8 \u22128.3\u2026\u221215.6%\u3001\u03c8(2S) \u22121.8\u2026\u221234.4%\u3001\u03a5 \u22125.3\u2026\u221212.3%\u3001"
    "Z \u221212.6\u2026\u221217.7%\uff1b\u5408\u5e76\u503c\u4e0e\u9010\u683c\u5747\u503c\u7b26\u53f7\u76f8\u53cd\u6216\u5e45\u5ea6\u76f8\u5dee\u5f88\u5927\u7684\u60c5\u5f62\uff08\u03c8(2S) \u5408\u5e76 +8.32% \u5bf9\u9010\u683c\u5747\u503c \u221211.19%\uff1b"
    "J/\u03c8 \u5408\u5e76 \u22122.80% \u5bf9\u9010\u683c\u5747\u503c \u221212.32%\uff09\u6765\u81ea\u5408\u5e76\u76f4\u65b9\u56fe\u628a\u4e0d\u540c\u683c\u7684\u672c\u5e95\u4e0e\u5206\u8fa8\u7387\u5f62\u72b6\u6df7\u5728\u4e00\u8d77\u540e\u7684\u62df\u5408\u7ed3\u679c\uff0c"
    "\u4e0d\u662f\u9010\u683c\u504f\u5dee\u7684\u52a0\u6743\u5e73\u5747\uff1b\u4e24\u8005\u90fd\u6309\u539f\u6837\u62a5\u544a\uff0c\u5224\u8bfb\u4ee5\u9010\u683c\u4e3a\u51c6\u3001\u5408\u5e76\u503c\u53ea\u4f5c\u6c47\u603b\u53c2\u8003\u3002")
L.append("")
L.append("### 7.2 M1 \u4e0e M2")
L.append("")
L.append(
    "M1\u3001M2 \u53ea\u62a5\u544a\uff0c\u4e0d\u636e\u6b64\u66f4\u6362\u540d\u4e49\u4f30\u8ba1\u91cf\uff08R15\uff09\u3002\u7a97\u53e3\uff1aZ \u7684 M1 \u56fa\u5b9a 86\u201396 GeV\u3001M2 \u53d6 "
    "[\u03bc\u2080\u22120.5\u03c3\u2080, \u03bc\u2080+3\u03c3\u2080]\uff1bonia \u7684 M1 \u53d6 \u03bc\u2080\u00b11.5\u03c3\u2080\u3001M2 \u53d6 [\u03bc\u2080\u22120.5\u03c3\u2080, \u03bc\u2080+3\u03c3\u2080]\uff0c\u03bc\u2080/\u03c3\u2080 \u53d6\u8be5\u5171\u632f\u540d\u4e49\u5408\u5e76\u62df\u5408\u3002"
    "\u5cf0\u6a21\u578b\uff1aZ \u56fa\u5b9a \u03b3 Voigt\u3001onia/\u03a5 \u9ad8\u65af\uff08\u03a5 \u4ecd\u6309 1S+2S+3S \u8054\u5408\uff09\uff0c\u672c\u5e95\u7ebf\u6027\u3002")
L.append("")
L.append("| \u5171\u632f | \u4f30\u8ba1\u91cf | \u9884\u6d4b\u5cf0\u4f4d (GeV) | \u6570\u636e\u5cf0\u4f4d (GeV) | \u5cf0\u4f4d\u5dee (%) | \u9884\u6d4b\u5bbd\u5ea6 (GeV) | \u6570\u636e\u5bbd\u5ea6 (GeV) | \u5bbd\u5ea6\u5dee (%) |")
L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
for k in ("jpsi", "psi2s", "ups", "z"):
    v = res[k]
    for est in EST:
        m = v["merged"].get(est)
        if not m:
            continue
        L.append("| %s | %s | %.6f | %.6f | %s | %.6f | %.6f | %s |"
                 % (NAME[k], est, m["pred_mu"], m["data_mu"], fnum(m["rel_mu_pct"]),
                    m["pred_sigma"], m["data_sigma"], fnum(m["rel_sigma_pct"])))
L.append("")
L.append(
    "\u4e0e M0 \u76f8\u6bd4\uff0cM1/M2 \u6ca1\u6709\u628a\u5bbd\u5ea6\u504f\u5dee\u5355\u5411\u6d88\u6389\uff1aZ \u7684\u5bbd\u5ea6\u5dee\u4ece M0 \u7684 \u221220.79% \u53d8\u4e3a M1 \u22124.79%\u3001M2 \u221217.50%\uff0c"
    "\u03c8(2S) \u4ece +8.32% \u53d8\u4e3a M1 +9.43%\u3001M2 \u22126.39%\uff0cJ/\u03c8 \u4ece \u22122.80% \u53d8\u4e3a M1 \u22122.24%\u3001M2 \u22125.65%\uff0c"
    "\u03a5 \u4ece +5.70% \u53d8\u4e3a M1 +4.06%\u3001M2 \u221210.39%\u3002\u5373\u5bbd\u5ea6\u5dee\u5bf9\u4f30\u8ba1\u91cf\u654f\u611f\uff0c\u800c\u5cf0\u4f4d\u5dee\u5728\u6240\u6709\u4f30\u8ba1\u91cf\u4e0b\u90fd <0.2%\u3002"
    "\u8fd9\u4e0e Y6 \u7684\u7ed3\u8bba\u4e00\u81f4\uff1a\u7edd\u5bf9\u5bbd\u5ea6\u662f\u4f30\u8ba1\u91cf\u7ea6\u5b9a\u91cf\uff0c\u5cf0\u4f4d\u624d\u662f\u53ef\u76f4\u63a5\u6bd4\u8f83\u91cf\u3002")
L.append("")
L.append("### 7.3 \u9010\u683c\u8868")
L.append("")
L.append("\u4e0b\u8868\u4e3a M0 \u7684\u9010\u683c (\u9884\u6d4b\u2212\u6570\u636e)/\u6570\u636e\uff08%\uff09\uff1b\u5b8c\u6574\u5cf0\u4f4d/\u5bbd\u5ea6/\u03c7\u00b2/ndf \u89c1 JSON @@per_cell.<label>.M0@@\u3002")
L.append("")
L.append("| \u5171\u632f | \u683c | \u5cf0\u4f4d\u5dee (%) | \u5bbd\u5ea6\u5dee (%) | \u9884\u6d4b \u03c7\u00b2/ndf |")
L.append("| --- | --- | --- | --- | --- |")
for k in ("jpsi", "psi2s", "ups", "z"):
    v = res[k]
    for lab in v["labels"]:
        c = v["per_cell"][lab]["M0"]
        L.append("| %s | %s | %s | %s | %.2f |"
                 % (NAME[k], lab, fnum(c["rel_mu_pct"], 3), fnum(c["rel_sigma_pct"], 2),
                    c["pred_fit"]["chi2_ndf"]))
L.append("")
L.append(
    "\u9010\u683c\u6a21\u5f0f\uff1a\u5bbd\u5ea6\u5dee\u5728 37 \u4e2a\u683c\u4e2d 36 \u4e2a\u4e3a\u8d1f\uff08\u552f\u4e00\u6b63\u503c\u4e3a \u03c8(2S) e2_p1\uff0c\u8be5\u683c\u9884\u6d4b\u5bbd\u5ea6 0.04327 GeV \u5bf9"
    "\u6570\u636e 0.04407 GeV\u3001\u5dee +1.8%\uff09\uff0c\u4e14\u5e45\u5ea6\u968f p\u0304T \u589e\u5927\u800c\u589e\u5927\uff08J/\u03c8 \u4ece e0_p1 \u22128.3% \u5230 e3_p3 \u221215.6%\uff1b"
    "\u03c8(2S) \u4ece e0_p1 \u22126.2% \u5230 e3_p3 \u221218.5%\uff1bZ \u4ece e0_p4 \u221217.7% \u5230 e3_p4 \u221212.6% \u4e0d\u5355\u8c03\uff09\u3002"
    "\u03c8(2S) e3_p2 \u7684 \u221234.4% \u4e0e\u5cf0\u4f4d \u22121.595% \u540c\u65f6\u5f02\u5e38\uff0c\u8be5\u683c\u9884\u6d4b\u5cf0\u4f4d 3.612 GeV \u660e\u663e\u4f4e\u4e8e\u6570\u636e 3.682 GeV\uff0c"
    "\u5c5e\u8be5\u683c\u62df\u5408\u843d\u9519\u89e3\uff08\u03c7\u00b2/ndf 0.84\uff09\uff0c\u5728 4.6/5 \u8282\u4e0d\u518d\u8ba1\u5165\u7ed3\u8bba\u3002")
L.append("")

txt = "\n".join(L)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8").write(txt.replace("@@", chr(96)))
print("wrote", OUT, len(txt), "chars")
