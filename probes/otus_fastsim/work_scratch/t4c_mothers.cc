// diagnostic: dump mother structure of onia particles in the first few events
#include "Pythia8/Pythia.h"
#include <iostream>
#include <fstream>
using namespace Pythia8;

int main(int argc, char** argv) {
  int nEv = (argc > 1) ? atoi(argv[1]) : 3;
  int seed = (argc > 2) ? atoi(argv[2]) : 20261501;
  int state = (argc > 3) ? atoi(argv[3]) : 443;
  std::string setFile = (argc > 4) ? argv[4] : "";
  Pythia pythia;
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  pythia.readString("Onia:all(3S1) = on");
  pythia.readString("Print:quiet = on");
  for (int id : {443, 100443, 553, 100553}) {
    pythia.readString(std::to_string(id) + ":onMode = off");
    pythia.readString(std::to_string(id) + ":onIfAny = 13");
  }
  if (!setFile.empty()) {
    std::ifstream in(setFile);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      pythia.readString(line);
    }
  }
  if (!pythia.init()) { std::cout << "INIT_FAILED" << std::endl; return 1; }
  for (int iEv = 0; iEv < nEv; ++iEv) {
    if (!pythia.next()) continue;
    std::cout << "EVENT " << iEv << std::endl;
    for (int i = 0; i < pythia.event.size(); ++i) {
      int id = pythia.event[i].id();
      int aid = std::abs(id);
      if (aid != 443 && aid != 100443 && aid != 553 && aid != 100553) continue;
      int m1 = pythia.event[i].mother1(), m2 = pythia.event[i].mother2();
      std::cout << "  id=" << id << " status=" << pythia.event[i].status()
                << " m1=" << m1 << " m2=" << m2;
      if (m1 > 0 && m1 < pythia.event.size()) std::cout << " mid1=" << pythia.event[m1].id();
      if (m2 > 0 && m2 < pythia.event.size()) std::cout << " mid2=" << pythia.event[m2].id();
      std::cout << " m=" << pythia.event[i].m() << std::endl;
    }
  }
  return 0;
}
