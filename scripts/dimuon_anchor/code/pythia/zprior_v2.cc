// Physics-prior production, v2: dedicated production instead of minimum bias.
//
// WHAT WAS WRONG BEFORE
//   v1 used SoftQCD:inelastic, where J/psi appears at 1.35e-3 per event, so one
//   J/psi costs 742 events (1011 events/s -> 1.36 J/psi/s, ~11 h for 40M).
//   The dedicated key is Onia:all(3S1): measured 0.8465 J/psi per event and
//   0.96 mu+mu- pairs per event, a factor 628 improvement.
//   (An earlier probe used Charmonium:all(3S1), which is not a setting in 8.318,
//   and wrongly concluded that no dedicated production existed.)
//
// SOURCES
//   jpsi, psi2s, ups1s, ups2s : Onia:all(3S1) with forced mu+ mu- decays
//   z                         : WeakSingleBoson:ffbar2gmZ, mHat 60-120
//
// Output CSV: source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

static const int Q_ID[4] = {443, 100443, 553, 100553};
static const char* Q_NAME[4] = {"jpsi", "psi2s", "ups1s", "ups2s"};

static void forceMuMu(Pythia& p, int id) {
  p.readString(std::to_string(id) + ":onMode = off");
  p.readString(std::to_string(id) + ":onIfAny = 13");
}

int main(int argc, char** argv) {
  int nOnia = (argc > 1) ? atoi(argv[1]) : 2000000;
  int nZ = (argc > 2) ? atoi(argv[2]) : 200000;
  const char* out = (argc > 3) ? argv[3] : "/tmp/zprior_v2.csv";
  long cap = (argc > 4) ? atol(argv[4]) : 300000;   // per-resonance cap

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2\n");
  long nOut[5] = {0, 0, 0, 0, 0};

  // ---------------- quarkonia: dedicated 3S1 production ----------------
  {
    Pythia pythia;
    pythia.readString("Print:quiet = on");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Onia:all(3S1) = on");
    for (int id : Q_ID) forceMuMu(pythia, id);
    if (!pythia.init()) { printf("ONIA INIT FAILED\n"); return 1; }
    for (int i = 0; i < nOnia; ++i) {
      if (!pythia.next()) continue;
      for (int s = 0; s < 4; ++s) {
        if (nOut[s] >= cap) continue;
        bool has = false;
        for (int j = 0; j < pythia.event.size(); ++j)
          if (pythia.event[j].id() == Q_ID[s]) { has = true; break; }
        if (!has) continue;
        Vec4 psum; int idx[2] = {-1, -1}, nmu = 0;
        for (int j = 0; j < pythia.event.size(); ++j) {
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
        fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d\n",
                Q_NAME[s], m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
                (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
                (b.id() > 0 ? 1 : -1));
        ++nOut[s];
      }
    }
  }

  // ---------------- Z -> mu+ mu- ----------------
  {
    Pythia pythia;
    pythia.readString("Print:quiet = on");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
    forceMuMu(pythia, 23);
    pythia.readString("PhaseSpace:mHatMin = 60.");
    pythia.readString("PhaseSpace:mHatMax = 120.");
    if (!pythia.init()) { printf("Z INIT FAILED\n"); return 1; }
    for (int i = 0; i < nZ; ++i) {
      if (!pythia.next()) continue;
      Vec4 psum; int idx[2] = {-1, -1}, nmu = 0;
      for (int j = 0; j < pythia.event.size(); ++j) {
        const Particle& p = pythia.event[j];
        if (!p.isFinal() || std::abs(p.id()) != 13) continue;
        if (nmu < 2) idx[nmu] = j;
        psum += p.p(); ++nmu;
      }
      if (nmu != 2) continue;
      const Particle& a = pythia.event[idx[0]];
      const Particle& b = pythia.event[idx[1]];
      fprintf(f, "z,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d\n",
              psum.mCalc(), psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
              (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
              (b.id() > 0 ? 1 : -1));
      ++nOut[4];
    }
  }

  fclose(f);
  printf("priors written to %s\n", out);
  for (int s = 0; s < 4; ++s)
    printf("  %-7s %8ld pairs  (%.4f / onia event)\n", Q_NAME[s], nOut[s],
           double(nOut[s]) / std::max(nOnia, 1));
  printf("  %-7s %8ld pairs\n", "z", nOut[4]);
  return 0;
}
