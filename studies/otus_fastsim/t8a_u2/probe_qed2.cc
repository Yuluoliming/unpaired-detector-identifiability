// probe2: compact per-event summary of onia decay + QED radiation structure
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
using namespace Pythia8;

static bool descendsFrom(const Event& ev, int idx, int anc) {
  for (int guard = 0; guard < 200 && idx > 0; ++guard) {
    if (idx == anc) return true;
    int m1 = ev[idx].mother1();
    int m2 = ev[idx].mother2();
    if (m2 > 0 && m2 != idx) { if (descendsFrom(ev, m2, anc)) return true; }
    if (m1 == idx) return false;
    idx = m1;
  }
  return false;
}

int main(int argc, char** argv) {
  int nEvents = (argc > 1) ? atoi(argv[1]) : 200;
  int seed    = (argc > 2) ? atoi(argv[2]) : 20261107;
  int qed     = (argc > 3) ? atoi(argv[3]) : 1;
  int state   = (argc > 4) ? atoi(argv[4]) : 443;
  int dumpOne = (argc > 5) ? atoi(argv[5]) : -1;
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
  int nev = 0, nEvWithRad = 0, nEvNoMuCopy = 0, nEvBadTop = 0;
  long nGamFromMu = 0, nGamFromOnia = 0;
  int nEvTwo = 0;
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
    if (finMu.size() != 2) { printf("EV %d SKIP nmu=%zu\n", nev, finMu.size()); continue; }
    ++nEvTwo;
    int topId[2] = {pythia.event[finMu[0]].iTopCopyId(), pythia.event[finMu[1]].iTopCopyId()};
    int botId[2] = {pythia.event[finMu[0]].iBotCopyId(), pythia.event[finMu[1]].iBotCopyId()};
    // count muons in event record
    int nMuRec = 0;
    for (int j = 1; j < pythia.event.size(); ++j) if (std::abs(pythia.event[j].id()) == 13) ++nMuRec;
    if (nMuRec == 2) ++nEvNoMuCopy;
    // photons from muons / onia
    int nFromMu[2] = {0,0}, nFromOniaOnly = 0;
    Vec4 pFromMu[2];
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || p.id() != 22) continue;
      bool f1 = descendsFrom(pythia.event, j, topId[0]);
      bool f2 = descendsFrom(pythia.event, j, topId[1]);
      if (f1 || f2) { if (f1) { ++nFromMu[0]; pFromMu[0] += p.p(); } if (f2) { ++nFromMu[1]; pFromMu[1] += p.p(); } nGamFromMu++; }
      else if (descendsFrom(pythia.event, j, iOnia)) { ++nFromOniaOnly; nGamFromOnia++; }
    }
    if (nFromMu[0] + nFromMu[1] > 0) ++nEvWithRad;
    Vec4 pb0 = pythia.event[topId[0]].p(), pb1 = pythia.event[topId[1]].p();
    Vec4 pf0 = pythia.event[finMu[0]].p(), pf1 = pythia.event[finMu[1]].p();
    bool badTop = (pythia.event[topId[0]].mother1() != iOnia || pythia.event[topId[1]].mother1() != iOnia);
    if (badTop) ++nEvBadTop;
    double dmb = (pb0 + pb1 - pythia.event[iOnia].p()).mCalc();
    double dpb = (pb0 + pb1 + pFromMu[0] + pFromMu[1] - pf0 - pf1).mCalc();
    bool printThis = (nev <= 8) || (dumpOne > 0 && nev == dumpOne);
    if (printThis) {
      printf("EV %4d onia pT=%8.4f y=%7.3f m=%8.5f | nMuRec=%d topId=%d,%d botId=%d,%d botOK=%d badTop=%d | nGamMu=%d,%d ngamOniaOnly=%d | dmb=%.3e dpb=%.3e\n",
        nev, pythia.event[iOnia].pT(), pythia.event[iOnia].y(), pythia.event[iOnia].m(), nMuRec,
        topId[0], topId[1], botId[0], botId[1],
        (int)(botId[0]==finMu[0] && botId[1]==finMu[1]), (int)badTop,
        nFromMu[0], nFromMu[1], nFromOniaOnly, dmb, dpb);
    }
    if (dumpOne > 0 && nev == dumpOne) {
      for (int j = 1; j < pythia.event.size(); ++j) {
        const Particle& p = pythia.event[j];
        int aid = std::abs(p.id());
        bool interesting = (aid == 13) || (p.id() == 22 && descendsFrom(pythia.event, j, iOnia)) || (p.id() == state);
        if (!interesting) continue;
        printf("   j=%3d id=%5d st=%4d m1=%3d m2=%3d d1=%3d d2=%3d fin=%d pT=%9.5f eta=%9.4f E=%10.5f topId=%3d botId=%3d\n",
               j, p.id(), p.status(), p.mother1(), p.mother2(), p.daughter1(), p.daughter2(),
               (int)p.isFinal(), p.pT(), p.eta(), p.e(), p.iTopCopyId(), p.iBotCopyId());
      }
    }
  }
  printf("SUMMARY state=%d qed=%d nev=%d two_mu=%d frac_ev_with_mu_radiation=%.4f no_mu_copy=%.4f badTop=%.4f gamFromMu=%ld gamOniaOnly=%ld\n",
         state, qed, nev, nEvTwo, nEvTwo ? double(nEvWithRad)/nEvTwo : 0., nEvTwo ? double(nEvNoMuCopy)/nEvTwo : 0.,
         nEvTwo ? double(nEvBadTop)/nEvTwo : 0., nGamFromMu, nGamFromOnia);
  return 0;
}
