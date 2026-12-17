// T4b G2: onia prior generator with QED radiation in the decay to mu+mu-.
// Base: code/t4_e5_ups1s_gen.cc (which is dimuon_anchor\code\pythia\zprior_v2.cc
// plus an explicit Random:seed). Provenance sha256 of the base file is recorded in
// verify/T4/E5_ups1s_consistency.json and docs/T4_P0_REPORT.md section 5.
// Changes relative to the base (per task book R3, only these):
//   1. HadronLevel:QED = on|off from the command line (the setting that enables
//      photon radiation in particle decays; documented in
//      ~/hep/pythia8/share/Pythia8/xmldoc/MasterSwitches.xml).
//   2. a state selector argument (443, 100443, 553); only rows for that state are
//      written, the other states are discarded.
//   3. three diagnostic columns appended: m_onium, n_fsr_gamma, e_fsr_gamma_sum.
// Production mechanism, forced mu+mu- decay of the four 3S1 states, and the
// "exactly two final muons" requirement are unchanged. No generation-level mass
// window is applied.
// "Decay-chain photon": final-state photon (id 22) whose recursive mother chain
// contains the onia particle index or one of the two final muons.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

// True if particle idx is a descendant (including itself) of ancestor anc.
static bool descendsFrom(const Event& ev, int idx, int anc) {
  for (int guard = 0; guard < 200 && idx > 0; ++guard) {
    if (idx == anc) return true;
    int m1 = ev[idx].mother1();
    int m2 = ev[idx].mother2();
    if (m2 > 0 && m2 != idx) {
      if (descendsFrom(ev, m2, anc)) return true;
    }
    if (m1 == idx) return false;
    idx = m1;
  }
  return false;
}

int main(int argc, char** argv) {
  // usage: t4b_onia_fsr_gen nEvents seed out.csv tag state [hadronLevelQED 1|0]
  if (argc < 6) {
    printf("usage: %s nEvents seed out.csv tag state [qed=1]\n", argv[0]);
    return 1;
  }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];
  int state   = atoi(argv[5]);
  int qed     = (argc > 6) ? atoi(argv[6]) : 1;
  const char* srcname = (state == 443) ? "jpsi" : (state == 100443) ? "psi2s" : (state == 553) ? "ups1s" : "unknown";

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,m_onium,n_fsr_gamma,e_fsr_gamma_sum\n");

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
  if (!pythia.init()) { printf("ONIA INIT FAILED\n"); return 1; }

  long nHas = 0, nAccepted = 0, nGammaTot = 0;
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
    const Particle& a = pythia.event[idx[0]];
    const Particle& b = pythia.event[idx[1]];
    double m = psum.mCalc();
    if (!std::isfinite(m)) continue;
    int nGam = 0;
    double eGam = 0.;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || p.id() != 22) continue;
      if (descendsFrom(pythia.event, j, iOnia) ||
          descendsFrom(pythia.event, j, idx[0]) ||
          descendsFrom(pythia.event, j, idx[1])) {
        ++nGam; eGam += p.e();
      }
    }
    fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d,%.6f,%d,%.6f\n",
            srcname, m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
            (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
            (b.id() > 0 ? 1 : -1), pythia.event[iOnia].m(), nGam, eGam);
    ++nAccepted; nGammaTot += nGam;
  }
  fclose(f);
  printf("BATCH %s seed=%d events=%d state=%d qed=%d has=%ld accepted=%ld ngamma_tot=%ld\n",
         tag, seed, nEvents, state, qed, nHas, nAccepted, nGammaTot);
  return 0;
}
