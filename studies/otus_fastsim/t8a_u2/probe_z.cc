// Probe: Z sample structure (which particle is the mother of the muon top copies?)
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fstream>
#include <cmath>
using namespace Pythia8;
int main(int argc, char** argv) {
  int nEvents = atoi(argv[1]); int seed = atoi(argv[2]); const char* sf = argv[3];
  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::string(argv[2]));
  pythia.readString("HadronLevel:QED = on");
  std::ifstream in(sf); std::string line;
  while (std::getline(in, line)) {
    size_t h = line.find('#'); if (h != std::string::npos) line = line.substr(0, h);
    size_t a = line.find_first_not_of(" \t\r\n"); if (a == std::string::npos) continue;
    size_t b = line.find_last_not_of(" \t\r\n"); line = line.substr(a, b - a + 1);
    pythia.readString(line);
  }
  if (!pythia.init()) return 2;
  int dumped = 0, idCount[4000] = {0};
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (p.isFinal() && std::abs(p.id()) == 13) {
        int t = p.iTopCopyId();
        int m1 = (t > 0) ? pythia.event[t].mother1() : -1;
        int m2 = (t > 0) ? pythia.event[t].mother2() : -1;
        int id1 = (m1 > 0) ? pythia.event[m1].id() : 0;
        int id2 = (m2 > 0) ? pythia.event[m2].id() : 0;
        if (dumped < 12) {
          printf("final mu %d: top=%d mom1=%d(id=%d,st=%d) mom2=%d(id=%d,st=%d)\n", j, t, m1, id1,
                 m1 > 0 ? pythia.event[m1].status() : 0, m2, id2, m2 > 0 ? pythia.event[m2].status() : 0);
        }
      }
    }
    if (dumped < 3) {
      printf("-- event %d record head:\n", i);
      for (int j = 1; j < std::min(30, pythia.event.size()); ++j) {
        const Particle& p = pythia.event[j];
        printf("   [%d] id=%d st=%d m1=%d m2=%d d1=%d pT=%.3f m=%.3f fin=%d\n", j, p.id(), p.status(), p.mother1(), p.mother2(), p.daughter1(), p.pT(), p.m(), (int)p.isFinal());
      }
      dumped = 3;
    }
  }
  printf("PROBE done\n");
  return 0;
}
