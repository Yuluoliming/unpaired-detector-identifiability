// probe3: dump muon/onium/photon structure for selected events
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
using namespace Pythia8;

int main(int argc, char** argv) {
  int nEvents = (argc > 1) ? atoi(argv[1]) : 300;
  int seed    = (argc > 2) ? atoi(argv[2]) : 20261107;
  int qed     = (argc > 3) ? atoi(argv[3]) : 1;
  int state   = (argc > 4) ? atoi(argv[4]) : 443;
  int dump1   = (argc > 5) ? atoi(argv[5]) : -1;
  int dump2   = (argc > 6) ? atoi(argv[6]) : -1;
  int dump3   = (argc > 7) ? atoi(argv[7]) : -1;
  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  pythia.readString("Onia:all(3S1) = on");
  const int Q_ID[4] = {443, 100443, 553, 100553};
  for (int i = 0; i < 4; ++i) {
    pythia.readString(std::to_string(Q_ID[i]) + ":onMode = off");
    pythia.readString(std::to_string(Q_ID[i]) + ":onIfAny = 13");
  }
  pythia.readString(std::string("HadronLevel:QED = ") + (qed ? "on" : "off"));
  if (!pythia.init()) { printf("INIT FAILED\n"); return 2; }
  int nev = 0; int nextBadToDump = 0;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    int iOnia = -1;
    for (int j = 1; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == state) { iOnia = j; break; }
    if (iOnia < 0) continue;
    ++nev;
    std::vector<int> finMu;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (p.isFinal() && std::abs(p.id()) == 13) finMu.push_back(j);
    }
    bool badTop = false;
    for (size_t k = 0; k < finMu.size(); ++k) {
      int t = pythia.event[finMu[k]].iTopCopyId();
      if (t > 0 && pythia.event[t].mother1() != iOnia && pythia.event[t].mother2() != iOnia) badTop = true;
      if (t <= 0) badTop = true;
    }
    bool doDump = (nev == dump1 || nev == dump2 || nev == dump3) || (badTop && nextBadToDump < 2);
    if (badTop && nextBadToDump < 2) ++nextBadToDump;
    if (!doDump) continue;
    printf("=== EVENT %d oniaIdx=%d nmuFinal=%zu badTop=%d onia pT=%.5f y=%.5f m=%.6f E=%.6f\n",
           nev, iOnia, finMu.size(), (int)badTop, pythia.event[iOnia].pT(), pythia.event[iOnia].y(), pythia.event[iOnia].m(), pythia.event[iOnia].e());
    // print all muons, all photons that are daughters of onia or of muons, and all mothers of final muons
    std::vector<int> show;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (std::abs(p.id()) == 13 || p.id() == state) show.push_back(j);
    }
    for (size_t s = 0; s < show.size(); ++s) {
      const Particle& p = pythia.event[show[s]];
      printf("  MU j=%4d id=%5d st=%4d m1=%4d m2=%4d d1=%4d d2=%4d fin=%d pT=%9.5f eta=%9.4f phi=%7.4f m=%8.5f E=%11.5f topId=%4d botId=%4d\n",
             show[s], p.id(), p.status(), p.mother1(), p.mother2(), p.daughter1(), p.daughter2(),
             (int)p.isFinal(), p.pT(), p.eta(), p.phi(), p.m(), p.e(), p.iTopCopyId(), p.iBotCopyId());
    }
    // daughters of onium
    printf("  onia daughters: ");
    for (int d = 1; d < pythia.event.size(); ++d) {
      if (pythia.event[d].mother1() == iOnia || pythia.event[d].mother2() == iOnia)
        printf("[%d id=%d st=%d pT=%.5f E=%.5f] ", d, pythia.event[d].id(), pythia.event[d].status(), pythia.event[d].pT(), pythia.event[d].e());
    }
    printf("\n");
    // photons: those with |eta|<3 and e>0.1
    printf("  photons(E>0.05): ");
    int nshown = 0;
    for (int j = 1; j < pythia.event.size() && nshown < 12; ++j) {
      const Particle& p = pythia.event[j];
      if (p.isFinal() && p.id() == 22 && p.e() > 0.05) {
        printf("[j=%d m1=%d E=%.4f eta=%.2f] ", j, p.mother1(), p.e(), p.eta()); ++nshown;
      }
    }
    printf("\n");
  }
  return 0;
}
