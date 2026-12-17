// jpsi_gen_v2 (2026-11-24): scripts/otus_fastsim/code/t4c_onia_bias_gen.cc (sha256 aa57d4f9...) with a memo in the
// ancestor search and nothing else changed; written by make_v2.py.  The text below is the base's header.
// T4c K4: phase-space biased onia prior generator, with per-event weight.
// Base: code/t4b_onia_fsr_gen.cc (sha256 f0c7c8ba... recorded in
//   docs/T4c_STATUS.md), which in turn is code/t4_e5_ups1s_gen.cc plus the
//   HadronLevel:QED switch and two diagnostic columns.
// Changes relative to the base (per task book R3, only these four groups):
//   (a) phase-space bias settings are read from a settings file and applied
//       (PhaseSpace:bias2Selection / Pow / Ref);
//   (b) the produced onia state is restricted by settings read from the same
//       file (Charmonium:states(3S1) / Bottomonium:states(3S1) and the matching
//       pvec/fvec entries);
//   (c) the per-event weight Info::weight() is written as an extra column and
//       the batch statistics (sum of weights, sum of squared weights, sigmaGen,
//       sigmaErr) are printed on the BATCH line;
//   (d) the K4 storage filter is applied: both final muons pT > 2.5 GeV and
//       |eta| < 2.5.  All counters are printed both before and after the cut.
// Production mechanism, forced mu+mu- decay, and the "exactly two final muons"
// requirement are unchanged.
// usage: t4c_onia_bias_gen nEvents seed out.csv tag state settingsFile qed
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <algorithm>
#include <vector>
using namespace Pythia8;

// True if particle idx is a descendant (including itself) of ancestor anc: the same relation as in the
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

int main(int argc, char** argv) {
  if (argc < 8) {
    printf("usage: %s nEvents seed out.csv tag state settingsFile qed\n", argv[0]);
    return 1;
  }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];
  int state   = atoi(argv[5]);
  const char* sf = argv[6];
  int qed     = atoi(argv[7]);
  const char* srcname = (state == 443) ? "jpsi"
                      : (state == 100443) ? "psi2s"
                      : (state == 553) ? "ups1s" : "unknown";

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,m_onium,n_fsr_gamma,e_fsr_gamma_sum,weight\n");

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::string(argv[2]));
  pythia.readString("Onia:all(3S1) = on");
  const int Q_ID[4] = {443, 100443, 553, 100553};
  for (int i = 0; i < 4; ++i) {
    pythia.readString(std::to_string(Q_ID[i]) + ":onMode = off");
    pythia.readString(std::to_string(Q_ID[i]) + ":onIfAny = 13");
  }
  if (qed) pythia.readString("HadronLevel:QED = on");
  else     pythia.readString("HadronLevel:QED = off");
  // (a)(b) restriction and bias settings, applied verbatim from the file.
  std::ifstream in(sf);
  if (!in) { printf("cannot open settings %s\n", sf); return 1; }
  std::string line;
  while (std::getline(in, line)) {
    size_t h = line.find('#');
    if (h != std::string::npos) line = line.substr(0, h);
    size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    size_t b = line.find_last_not_of(" \t\r\n");
    line = line.substr(a, b - a + 1);
    if (!pythia.readString(line)) printf("SETTINGS_LINE_REJECTED %s\n", line.c_str());
  }
  if (!pythia.init()) { printf("ONIA INIT FAILED\n"); return 2; }

  long nHas = 0, nTwo = 0, nAcc = 0, nGammaTot = 0;
  double sumW = 0., sumW2 = 0., sumWacc = 0., sumW2acc = 0.;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    int iOnia = -1;
    for (int j = 1; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == state) { iOnia = j; break; }
    if (iOnia < 0) continue;
    ++nHas;
    Vec4 psum; int idx[2] = {-1, -1}, nmu = 0;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || std::abs(p.id()) != 13) continue;
      if (nmu < 2) idx[nmu] = j;
      psum += p.p(); ++nmu;
    }
    if (nmu != 2) continue;
    ++nTwo;
    const Particle& a = pythia.event[idx[0]];
    const Particle& b = pythia.event[idx[1]];
    double m = psum.mCalc();
    if (!std::isfinite(m)) continue;
    double w = pythia.info.weight();
    sumW += w; sumW2 += w * w;
    std::vector<signed char> mO(pythia.event.size(), -1), mA(pythia.event.size(), -1), mB(pythia.event.size(), -1);
    int nGam = 0;
    double eGam = 0.;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || p.id() != 22) continue;
      if (descendsFrom(pythia.event, j, iOnia, mO) ||
          descendsFrom(pythia.event, j, idx[0], mA) ||
          descendsFrom(pythia.event, j, idx[1], mB)) {
        ++nGam; eGam += p.e();
      }
    }
    // (d) K4 storage filter.
    if (!(a.pT() > 2.5 && std::abs(a.eta()) < 2.5 &&
          b.pT() > 2.5 && std::abs(b.eta()) < 2.5)) continue;
    fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d,%.6f,%d,%.6f,%.10g\n",
            srcname, m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
            (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
            (b.id() > 0 ? 1 : -1), pythia.event[iOnia].m(), nGam, eGam, w);
    ++nAcc; sumWacc += w; sumW2acc += w * w; nGammaTot += nGam;
  }
  fclose(f);
  printf("BATCH %s seed=%d events=%d state=%d qed=%d has=%ld two_mu=%ld stored=%ld ngamma_tot=%ld sumw=%.10g sumw2=%.10g sumw_stored=%.10g sumw2_stored=%.10g sigmaGen=%.10g sigmaErr=%.10g\n",
         tag, seed, nEvents, state, qed, nHas, nTwo, nAcc, nGammaTot,
         sumW, sumW2, sumWacc, sumW2acc,
         pythia.info.sigmaGen(), pythia.info.sigmaErr());
  return 0;
}
