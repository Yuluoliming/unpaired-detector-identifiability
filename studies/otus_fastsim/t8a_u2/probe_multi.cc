// Probe: inspect events where >2 final muons have a top copy whose mother is the
// decaying 3S1 state (fsr_v2 anomaly category "multi_pair").
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fstream>
#include <vector>
#include <cmath>
using namespace Pythia8;

int main(int argc, char** argv) {
  int nEvents = atoi(argv[1]);
  int seed = atoi(argv[2]);
  int state = atoi(argv[3]);
  const char* sf = argv[4];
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
  pythia.readString("HadronLevel:QED = on");
  std::ifstream in(sf); std::string line;
  while (std::getline(in, line)) {
    size_t h = line.find('#'); if (h != std::string::npos) line = line.substr(0, h);
    size_t a = line.find_first_not_of(" \t\r\n"); if (a == std::string::npos) continue;
    size_t b = line.find_last_not_of(" \t\r\n"); line = line.substr(a, b - a + 1);
    pythia.readString(line);
  }
  if (!pythia.init()) return 2;
  long nHas=0, n2=0, n3=0, n4=0, nConflict=0; int nDump=0;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    ++nHas;
    std::vector<int> finMu;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (p.isFinal() && std::abs(p.id()) == 13) finMu.push_back(j);
    }
    int iBos = -1, nFrom = 0; bool conflict = false;
    std::vector<int> tops, mus, mons;
    for (size_t k = 0; k < finMu.size(); ++k) {
      int t = pythia.event[finMu[k]].iTopCopyId();
      int m = -1;
      if (t > 0) {
        int m1 = pythia.event[t].mother1(), m2 = pythia.event[t].mother2();
        if (m1 > 0 && pythia.event[m1].id() == state) m = m1;
        else if (m2 > 0 && pythia.event[m2].id() == state) m = m2;
      }
      if (m < 0) continue;
      if (iBos < 0) iBos = m; else if (iBos != m) conflict = true;
      ++nFrom; tops.push_back(t); mus.push_back(finMu[k]); mons.push_back(m);
    }
    if (nFrom == 2 && !conflict) { ++n2; continue; }
    if (conflict) ++nConflict;
    if (nFrom == 3) ++n3; else if (nFrom >= 4) ++n4;
    if (nDump < 3) {
      ++nDump;
      printf("== DUMP event %d nFrom=%d conflict=%d iBos=%d\n", i, nFrom, (int)conflict, iBos);
      for (size_t k = 0; k < mus.size(); ++k)
        printf("   final mu idx=%d id=%d pT=%.4f  top=%d  mother=%d\n", mus[k], pythia.event[mus[k]].id(), pythia.event[mus[k]].pT(), tops[k], mons[k]);
      printf("   onium copy chain: ");
      for (int j = 1; j < pythia.event.size(); ++j) if (pythia.event[j].id() == state) printf("[%d st=%d m=%d d1=%d]", j, pythia.event[j].status(), pythia.event[j].mother1(), pythia.event[j].daughter1());
      printf("\n");
      for (size_t k = 0; k < mus.size(); ++k) {
        int cur = tops[k]; printf("   chain of mu top %d: ", cur);
        for (int step = 0; step < 12 && cur > 0; ++step) {
          const Particle& p = pythia.event[cur];
          printf("%d(id=%d,st=%d,m1=%d) <- ", cur, p.id(), p.status(), p.mother1());
          cur = p.mother1();
        }
        printf("\n");
      }
      for (int j = 1; j < pythia.event.size(); ++j) {
        const Particle& p = pythia.event[j];
        if (std::abs(p.id()) == 13 && !p.isFinal())
          printf("   intermediate mu idx=%d id=%d st=%d m1=%d d1=%d pT=%.4f\n", j, p.id(), p.status(), p.mother1(), p.daughter1(), p.pT());
      }
    }
  }
  printf("PROBE has=%ld two=%ld three=%ld fourplus=%ld conflict=%ld\n", nHas, n2, n3, n4, nConflict);
  return 0;
}
