// z-space truth prior generator.
//
// Roles
//   z-space = truth-level muon pairs (this program, Pythia in WSL)
//   x-space = reconstructed CMS dimuons (work/datasets/dimuon_pairs_v1)
// The transport model maps z -> x. NO paired (z,x) samples exist or are needed;
// the pairing is created internally by sampling the response model, and the
// resonance mass peaks + the measured anchor widths provide identification.
//
// Output: CSV with one row per generated dimuon pair
//   source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2
// source is "jpsi", "psi2s", "ups1s", "ups2s" or "z".
//
// Quarkonia come from Pythia's minimum-bias onia production (measured yields:
// J/psi 1.6e-3, psi(2S) 2.4e-4, Upsilon(1S) 6.0e-5 per inelastic event). Z comes
// from WeakSingleBoson with mHat in [60,120].
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

static const int Q_STATES[4] = {443, 100443, 553, 100553};
static const char* Q_NAMES[4] = {"jpsi", "psi2s", "ups1s", "ups2s"};

static void forceMuMu(Pythia& p, int id) {
  p.readString(std::to_string(id) + ":onMode = off");
  p.readString(std::to_string(id) + ":onIfAny = 13");
}

int main(int argc, char** argv) {
  int nMB = (argc > 1) ? atoi(argv[1]) : 2000000;
  int nZ  = (argc > 2) ? atoi(argv[2]) : 200000;
  const char* out = (argc > 3) ? argv[3] : "/tmp/zwriter.csv";

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2\n");

  long nOut[5] = {0, 0, 0, 0, 0};

  // ---------- quarkonia from minimum bias ----------
  {
    Pythia pythia;
    pythia.readString("Print:quiet = on");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("SoftQCD:inelastic = on");
    for (int id : Q_STATES) forceMuMu(pythia, id);
    if (!pythia.init()) { printf("MB INIT FAILED\n"); return 1; }
    for (int i = 0; i < nMB; ++i) {
      if (!pythia.next()) continue;
      for (int s = 0; s < 4; ++s) {
        int mother = -1;
        for (int j = 0; j < pythia.event.size(); ++j)
          if (pythia.event[j].id() == Q_STATES[s]) { mother = j; break; }
        if (mother < 0) continue;
        Vec4 psum; int muIdx[2] = {-1, -1}, nmu = 0;
        for (int j = 0; j < pythia.event.size(); ++j) {
          const Particle& p = pythia.event[j];
          if (!p.isFinal() || std::abs(p.id()) != 13) continue;
          if (nmu < 2) muIdx[nmu] = j;
          psum += p.p(); ++nmu;
        }
        if (nmu != 2) continue;
        const Particle& a = pythia.event[muIdx[0]];
        const Particle& b = pythia.event[muIdx[1]];
        double m = psum.mCalc();
        double pt = psum.pT(), y = psum.rap();
        if (!std::isfinite(m) || !std::isfinite(pt) || !std::isfinite(y)) continue;
        fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d\n",
                Q_NAMES[s], m, pt, y, a.pT(), a.eta(), a.phi(),
                (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
                (b.id() > 0 ? 1 : -1));
        ++nOut[s];
      }
    }
  }

  // ---------- Z -> mu+ mu- ----------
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
      Vec4 psum; int muIdx[2] = {-1, -1}, nmu = 0;
      for (int j = 0; j < pythia.event.size(); ++j) {
        const Particle& p = pythia.event[j];
        if (!p.isFinal() || std::abs(p.id()) != 13) continue;
        if (nmu < 2) muIdx[nmu] = j;
        psum += p.p(); ++nmu;
      }
      if (nmu != 2) continue;
      const Particle& a = pythia.event[muIdx[0]];
      const Particle& b = pythia.event[muIdx[1]];
      double m = psum.mCalc();
      fprintf(f, "z,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d\n",
              m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
              (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
              (b.id() > 0 ? 1 : -1));
      ++nOut[4];
    }
  }

  fclose(f);
  printf("z-space prior written to %s\n", out);
  for (int s = 0; s < 4; ++s)
    printf("  %-8s %8ld pairs  (rate %.3e / inelastic event)\n",
           Q_NAMES[s], nOut[s], double(nOut[s]) / std::max(nMB, 1));
  printf("  %-8s %8ld pairs\n", "z", nOut[4]);
  return 0;
}
