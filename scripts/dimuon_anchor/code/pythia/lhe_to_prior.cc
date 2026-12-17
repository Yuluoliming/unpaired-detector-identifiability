// Read a Madgraph LHE file and shower/hadronise it with Pythia 8, then dump the
// final-state muon pairs. This is the decoupled "MG5 matrix element + Pythia
// shower" chain: MG5 writes unweighted_events.lhe(.gz), Pythia reads it via
// Beams:LHEF. (MG5's internal `shower = PYTHIA8` hook is a run_card key that
// 3.5.8 ignores unless the card is expanded with `update to_full`, so the LHE
// route is both simpler and more standard.)
//
// Usage:  lhe_to_prior <file.lhe.gz> <out.csv> [label]
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 3) { printf("usage: %s <lhe> <csv> [label]\n", argv[0]); return 1; }
  const char* lhe = argv[1];
  const char* out = argv[2];
  const char* label = (argc > 3) ? argv[3] : "z";

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2\n");

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString(std::string("Beams:LHEF = ") + lhe);
  pythia.readString("Beams:frameType = 4");
  // shower and hadronise, but keep the Z -> mu+ mu- already present in the LHE
  for (int id : {23}) {
    pythia.readString(std::to_string(id) + ":onMode = off");
    pythia.readString(std::to_string(id) + ":onIfAny = 13");
  }
  // Optional 4th argument: "noqed" switches OFF lepton QED radiation in the
  // timelike shower (TimeShower:QEDshowerByL, on by default). The difference
  // between the two runs is exactly the final-state-radiation effect on the
  // reconstructed dimuon mass.
  if (argc > 4 && std::string(argv[4]) == "noqed") {
    pythia.readString("TimeShower:QEDshowerByL = off");
    printf("QED radiation from leptons: OFF\n");
  } else {
    printf("QED radiation from leptons: ON (Pythia default)\n");
  }
  if (!pythia.init()) { printf("INIT FAILED (check the LHE path)\n"); return 2; }

  long n = 0, nacc = 0;
  // LHE input ends when next() returns false
  while (true) {
    if (!pythia.next()) break;
    ++n;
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
            label, m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
            (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
            (b.id() > 0 ? 1 : -1));
    ++nacc;
  }
  fclose(f);
  printf("read %ld LHE events, wrote %ld mu+mu- pairs to %s\n", n, nacc, out);
  return 0;
}
