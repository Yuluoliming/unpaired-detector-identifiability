// probe4: dump events with exactly 2 final muons but bad top tracing
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
using namespace Pythia8;

static void printChain(const Event& ev, int idx) {
  printf("    chain: ");
  for (int g = 0; g < 10 && idx > 0; ++g) {
    const Particle& p = ev[idx];
    printf("[%d id=%d st=%d m1=%d m2=%d pT=%.4f E=%.4f] ", idx, p.id(), p.status(), p.mother1(), p.mother2(), p.pT(), p.e());
    int nxt = p.mother1();
    if (nxt == idx || nxt <= 0) break;
    idx = nxt;
  }
  printf("\n");
}

int main(int argc, char** argv) {
  int nEvents = (argc > 1) ? atoi(argv[1]) : 2000;
  int seed    = (argc > 2) ? atoi(argv[2]) : 20261107;
  int state   = (argc > 3) ? atoi(argv[3]) : 443;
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
  pythia.readString("HadronLevel:QED = on");
  if (!pythia.init()) { printf("INIT FAILED\n"); return 2; }
  int nev = 0, nDump = 0, nTwo = 0, nTwoBad = 0, nMulti = 0, nNoOniaDau = 0;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    int iOnia = -1;
    for (int j = 1; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == state) { iOnia = j; break; }
    if (iOnia < 0) continue;
    ++nev;
    std::vector<int> finMu;
    for (int j = 1; j < pythia.event.size(); ++j)
      if (pythia.event[j].isFinal() && std::abs(pythia.event[j].id()) == 13) finMu.push_back(j);
    if (finMu.size() != 2) { ++nMulti; continue; }
    ++nTwo;
    // classify each muon: does its top copy have the onia as mother?
    int oniaDau[2] = {-1,-1}, nOniaDau = 0, nBad = 0;
    for (int k = 0; k < 2; ++k) {
      int t = pythia.event[finMu[k]].iTopCopyId();
      bool ok = (t > 0) && (pythia.event[t].mother1() == iOnia || pythia.event[t].mother2() == iOnia);
      if (ok) oniaDau[nOniaDau++] = finMu[k];
      else ++nBad;
    }
    if (nBad == 0) continue;
    ++nTwoBad;
    if (nDump >= 3) continue;
    ++nDump;
    printf("=== EVENT %d oniaIdx=%d nmu=2 badMu=%d onia pT=%.5f y=%.5f m=%.6f\n", nev, iOnia, nBad, pythia.event[iOnia].pT(), pythia.event[iOnia].y(), pythia.event[iOnia].m());
    printf("  onia daughters:");
    for (int d = 1; d < pythia.event.size(); ++d)
      if (pythia.event[d].mother1() == iOnia || pythia.event[d].mother2() == iOnia)
        printf(" [%d id=%d st=%d pT=%.4f E=%.4f]", d, pythia.event[d].id(), pythia.event[d].status(), pythia.event[d].pT(), pythia.event[d].e());
    printf("\n");
    for (int k = 0; k < 2; ++k) {
      const Particle& p = pythia.event[finMu[k]];
      printf("  finalMu j=%d id=%d pT=%.5f eta=%.4f topId=%d botId=%d\n", finMu[k], p.id(), p.pT(), p.eta(), p.iTopCopyId(), p.iBotCopyId());
      printChain(pythia.event, finMu[k]);
    }
  }
  printf("SUMMARY nev=%d two=%d two_bad=%d multi=%d\n", nev, nTwo, nTwoBad, nMulti);
  return 0;
}
