// T4c K1 diagnostic: verify that the single-state restriction produces only the
// wanted 3S1 state, and that HadronLevel:QED still acts on the decay.
// Not a production program: it applies no storage cut and writes no CSV.
// Primary onia = particle with a 3S1 onia id whose mother is parton 1 or 2, i.e.
// produced directly in the hard subprocess (decay products excluded).
// usage: t4c_k1_statecheck nEvents seed state settingsFile qed
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fstream>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 6) { printf("usage: %s nEvents seed state settingsFile qed\n", argv[0]); return 1; }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  int state   = atoi(argv[3]);
  const char* sf = argv[4];
  int qed     = atoi(argv[5]);

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  pythia.readString("Onia:all(3S1) = on");
  const int Q_ID[5] = {443, 100443, 553, 100553, 200553};
  for (int i = 0; i < 4; ++i) {
    pythia.readString(std::to_string(Q_ID[i]) + ":onMode = off");
    pythia.readString(std::to_string(Q_ID[i]) + ":onIfAny = 13");
  }
  pythia.readString(qed ? "HadronLevel:QED = on" : "HadronLevel:QED = off");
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
  if (!pythia.init()) { printf("INIT FAILED\n"); return 2; }

  long nHasTarget = 0, nOtherEvent = 0, nTwoMu = 0, nLow30 = 0, nLow29 = 0;
  long prim[5] = {0, 0, 0, 0, 0};
  double sigma = 0., sigmaErr = 0.;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    bool hasTarget = false, hasOther = false;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      int id = p.id();
      int k = -1;
      for (int q = 0; q < 5; ++q) if (id == Q_ID[q]) k = q;
      if (k < 0) continue;
      bool primary = (p.mother1() <= 2) && (p.mother2() <= 2);
      if (primary) ++prim[k];
      if (id == state) hasTarget = true;
      else if (primary) hasOther = true;
    }
    if (hasTarget) ++nHasTarget;
    if (hasOther) ++nOtherEvent;
    Vec4 psum; int nmu = 0;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || std::abs(p.id()) != 13) continue;
      psum += p.p(); ++nmu;
    }
    if (nmu != 2) continue;
    ++nTwoMu;
    double m = psum.mCalc();
    if (m < 3.0) ++nLow30;
    if (m < 2.9) ++nLow29;
  }
  sigma = pythia.info.sigmaGen(); sigmaErr = pythia.info.sigmaErr();
  printf("CHECK events=%d state=%d qed=%d has_target=%ld other_state_events=%ld two_mu=%ld\n",
         nEvents, state, qed, nHasTarget, nOtherEvent, nTwoMu);
  printf("PRIMARY 443=%ld 100443=%ld 553=%ld 100553=%ld 200553=%ld\n",
         prim[0], prim[1], prim[2], prim[3], prim[4]);
  printf("LOWMASS two_mu=%ld m_lt_3.0=%ld (%.4f%%) m_lt_2.9=%ld (%.4f%%)\n",
         nTwoMu, nLow30, nTwoMu ? 100.0 * nLow30 / nTwoMu : 0.0,
         nLow29, nTwoMu ? 100.0 * nLow29 / nTwoMu : 0.0);
  printf("SIGMA sigmaGen=%.8g sigmaErr=%.8g\n", sigma, sigmaErr);
  return 0;
}
