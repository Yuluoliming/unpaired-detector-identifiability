// T4c K1 diagnostic v2: classify onia origin (direct production vs hadron decay).
// Direct = mother is absent or a technical 99xxxxxx intermediate (>= 9900000);
// decay = mother is a hadron (|id| < 9900000 and != 0).
#include "Pythia8/Pythia.h"
#include <iostream>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 5) { std::cout << "usage: nEvents seed state settingsFile [qed]" << std::endl; return 1; }
  int nEv    = atoi(argv[1]);
  int seed   = atoi(argv[2]);
  int state  = atoi(argv[3]);
  std::string setFile = argv[4];
  int qed    = (argc > 5) ? atoi(argv[5]) : 1;

  Pythia pythia;
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Onia:all(3S1) = on");
  for (int id : {443, 100443, 553, 100553}) {
    pythia.readString(std::to_string(id) + ":onMode = off");
    pythia.readString(std::to_string(id) + ":onIfAny = 13");
  }
  if (qed) pythia.readString("HadronLevel:QED = on");
  {
    std::ifstream in(setFile);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      pythia.readString(line);
    }
  }
  if (!pythia.init()) { std::cout << "INIT_FAILED" << std::endl; return 1; }

  const int NSTATE = 5;
  const int ids[NSTATE] = {443, 100443, 553, 100553, 200553};
  long direct[NSTATE] = {0}, decay[NSTATE] = {0};
  long nHas = 0, nTwoMu = 0, nOtherDirectEv = 0;
  long nAllMu = 0, nLow30 = 0, nLow29 = 0;
  long nPhotons = 0;
  double msum = 0.;

  for (int iEv = 0; iEv < nEv; ++iEv) {
    if (!pythia.next()) continue;
    Event& ev = pythia.event;
    bool hasTarget = false, otherDirect = false;
    int nMu = 0;
    Vec4 psum;
    for (int i = 0; i < ev.size(); ++i) {
      int id = ev[i].id(), aid = std::abs(id);
      int k = -1;
      for (int s = 0; s < NSTATE; ++s) if (ids[s] == aid) k = s;
      if (k >= 0) {
        int m1 = ev[i].mother1();
        int mid1 = (m1 > 0 && m1 < ev.size()) ? std::abs(ev[m1].id()) : 0;
        // production: mother absent, a technical 99xxxxxx intermediate, or a parton
        bool isDirect = (mid1 == 0) || (mid1 >= 9900000) || (mid1 <= 22);
        if (isDirect) { ++direct[k]; if (aid == state) hasTarget = true; else otherDirect = true; }
        else { ++decay[k]; }
      }
      if (ev[i].isFinal()) {
        if (aid == 13) { ++nMu; psum += ev[i].p(); }
        if (aid == 22) ++nPhotons;
      }
    }
    if (hasTarget) ++nHas;
    if (otherDirect) ++nOtherDirectEv;
    if (nMu == 2) {
      ++nTwoMu;
      double m = psum.mCalc();
      msum += m;
      if (m < 3.0) ++nLow30;
      if (m < 2.9) ++nLow29;
    }
  }
  std::cout << "CHECK events=" << nEv << " seed=" << seed << " state=" << state
            << " qed=" << qed << " has_target_event=" << nHas
            << " other_direct_state_events=" << nOtherDirectEv
            << " two_mu=" << nTwoMu << std::endl;
  std::cout << "DIRECT_TABLE";
  for (int s = 0; s < NSTATE; ++s) std::cout << " " << ids[s] << "=" << direct[s];
  std::cout << std::endl;
  std::cout << "DECAY_TABLE";
  for (int s = 0; s < NSTATE; ++s) std::cout << " " << ids[s] << "=" << decay[s];
  std::cout << std::endl;
  std::cout << "LOWMASS two_mu=" << nTwoMu << " m_lt_3.0=" << nLow30
            << " (" << (nTwoMu ? 100.0 * nLow30 / nTwoMu : 0.0) << "%)"
            << " m_lt_2.9=" << nLow29
            << " (" << (nTwoMu ? 100.0 * nLow29 / nTwoMu : 0.0) << "%)"
            << " mean_m=" << (nTwoMu ? msum / nTwoMu : 0.0) << std::endl;
  std::cout << "PHOTONS mean=" << (nEv ? double(nPhotons) / nEv : 0.0) << std::endl;
  pythia.stat();
  return 0;
}
