# -*- coding: utf-8 -*-
"""Writes jpsi_gen_v2.cc from the unchanged source scripts/otus_fastsim/code/t4c_onia_bias_gen.cc.

The only change: the search "does this photon descend from the onium or from one of the two muons" keeps a
memo per event.  The base follows mother1 in a loop and recurses into mother2 at every step without a memo,
so the number of paths grows exponentially in events with many particles (high pT): single events took
minutes.  The relation computed is the same (reach the ancestor through mother1 or mother2 links); the base
also gives up after 200 steps along one mother1 chain, which v2 does not.  Known answer: same seed and
settings give byte-identical output (run_identity.sh).
"""
import hashlib
import io
import os

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
SRC = os.path.join(ROOT, "scripts", "otus_fastsim", "code", "t4c_onia_bias_gen.cc")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jpsi_gen_v2.cc")
SHA = "aa57d4f9072bf65dad1650cfd1b6d0277c636c433e235703cecf70214c69a3a7"

raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest() == SHA, "base source changed"
s = raw.decode("utf-8").replace("\r\n", "\n")


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:40], s.count(a))
    s = s.replace(a, b)


a = s.index("// True if particle idx is a descendant")
b = s.index("int main(int argc, char** argv) {")
s = s[:a] + '''// True if particle idx is a descendant (including itself) of ancestor anc: the same relation as in the
// base (anc is reached through mother1 or mother2 links), with a memo per event and per ancestor.
// memo: -1 not yet known, 0 no, 1 yes.  A particle met again while it is being worked on counts as no.
static bool descendsFrom(const Event& ev, int idx, int anc, std::vector<signed char>& memo) {
  if (idx <= 0) return false;
  if (idx == anc) return true;
  if (memo[idx] >= 0) return memo[idx] == 1;
  memo[idx] = 0;
  int m1 = ev[idx].mother1();
  int m2 = ev[idx].mother2();
  bool r = false;
  if (m2 > 0 && m2 != idx) r = descendsFrom(ev, m2, anc, memo);
  if (!r && m1 != idx) r = descendsFrom(ev, m1, anc, memo);
  memo[idx] = r ? 1 : 0;
  return r;
}

''' + s[b:]
rep("#include <algorithm>\n", "#include <algorithm>\n#include <vector>\n")
rep("    int nGam = 0;\n", "    std::vector<signed char> mO(pythia.event.size(), -1), mA(pythia.event.size(), -1), mB(pythia.event.size(), -1);\n    int nGam = 0;\n")
rep("      if (descendsFrom(pythia.event, j, iOnia) ||\n          descendsFrom(pythia.event, j, idx[0]) ||\n          descendsFrom(pythia.event, j, idx[1])) {",
    "      if (descendsFrom(pythia.event, j, iOnia, mO) ||\n          descendsFrom(pythia.event, j, idx[0], mA) ||\n          descendsFrom(pythia.event, j, idx[1], mB)) {")
rep("// T4c K4: phase-space biased onia prior generator, with per-event weight.\n",
    "// jpsi_gen_v2 (2026-11-24): scripts/otus_fastsim/code/t4c_onia_bias_gen.cc (sha256 aa57d4f9...) with a memo in the\n"
    "// ancestor search and nothing else changed; written by make_v2.py.  The text below is the base's header.\n"
    "// T4c K4: phase-space biased onia prior generator, with per-event weight.\n")
io.open(OUT, "w", encoding="utf-8", newline="\n").write(s)
print("written", OUT, hashlib.sha256(s.encode("utf-8")).hexdigest())
