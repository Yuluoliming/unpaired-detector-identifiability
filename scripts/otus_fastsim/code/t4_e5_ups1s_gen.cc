// T4 E5: Upsilon(1S) prior generator.
// Source of the generation settings reproduced here:
//   C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code\pythia\zprior_v2.cc
//   (sha256 recorded in verify/T4/E4_prior_provenance.json)
// Differences from that file: (1) an explicit Random:seed is set per batch,
// (2) only Upsilon(1S) (PDG 553) rows are written; the event loop, the onia
// production switch, the forced mu+mu- decay for all four 3S1 states and the
// "exactly two final muons" requirement are unchanged.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 5) { printf("usage: %s nEvents seed out.csv tag\n", argv[0]); return 1; }
  int nOnia = atoi(argv[1]);
  int seed  = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2\n");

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
  if (!pythia.init()) { printf("ONIA INIT FAILED\n"); return 1; }

  long n553 = 0, nAccepted = 0;
  for (int i = 0; i < nOnia; ++i) {
    if (!pythia.next()) continue;
    bool has = false;
    for (int j = 0; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == 553) { has = true; break; }
    if (!has) continue;
    ++n553;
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
    fprintf(f, "ups1s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d\n",
            m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
            (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
            (b.id() > 0 ? 1 : -1));
    ++nAccepted;
  }
  fclose(f);
  printf("BATCH %s seed=%d events=%d has553=%ld accepted=%ld\n",
         tag, seed, nOnia, n553, nAccepted);
  return 0;
}
