// probe: inspect Pythia8 event record for onia decays with HadronLevel:QED
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  int nEvents = (argc > 1) ? atoi(argv[1]) : 20;
  int seed    = (argc > 2) ? atoi(argv[2]) : 20261107;
  int qed     = (argc > 3) ? atoi(argv[3]) : 1;
  int state   = (argc > 4) ? atoi(argv[4]) : 443;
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
  int nev = 0;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    int iOnia = -1;
    for (int j = 1; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == state) { iOnia = j; break; }
    if (iOnia < 0) continue;
    ++nev;
    const Particle& on = pythia.event[iOnia];
    printf("EVENT %d oniaIdx=%d id=%d m=%.6f pT=%.6f y=%.6f phi=%.6f E=%.6f px=%.6f py=%.6f pz=%.6f\n",
           nev, iOnia, state, on.m(), on.pT(), on.y(), on.phi(), on.e(), on.px(), on.py(), on.pz());
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      int aid = std::abs(p.id());
      if (aid == 13 || p.id() == 22 || p.id() == state) {
        printf("  j=%3d id=%6d st=%4d m1=%3d m2=%3d d1=%3d d2=%3d fin=%d pT=%9.5f eta=%9.4f phi=%7.4f m=%8.5f E=%10.5f top=%3d bot=%3d topId=%3d botId=%3d\n",
               j, p.id(), p.status(), p.mother1(), p.mother2(), p.daughter1(), p.daughter2(),
               (int)p.isFinal(), p.pT(), p.eta(), p.phi(), p.m(), p.e(),
               p.iTopCopy(), p.iBotCopy(), p.iTopCopyId(), p.iBotCopyId());
      }
    }
    // momentum checks
    int nmu = 0; Vec4 sumFinMu, sumTopMu; int topIdx[2] = {-1,-1};
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || std::abs(p.id()) != 13) continue;
      sumFinMu += p.p();
      if (nmu < 2) { topIdx[nmu] = p.iTopCopyId(); }
      if (nmu < 2 && p.iTopCopyId() > 0) sumTopMu += pythia.event[p.iTopCopyId()].p();
      ++nmu;
    }
    printf("  CHECK nmu=%d | pFinMu(m=%.6f,pT=%.5f) | pTopMu(m=%.6f,pT=%.5f) | onia(m=%.6f,pT=%.5f) | topIdx=%d,%d\n",
           nmu, sumFinMu.mCalc(), sumFinMu.pT(), sumTopMu.mCalc(), sumTopMu.pT(), on.m(), on.pT(), topIdx[0], topIdx[1]);
  }
  return 0;
}
