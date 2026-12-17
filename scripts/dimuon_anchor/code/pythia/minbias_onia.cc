// Do Pythia minimum-bias events contain the dimuon resonances by default?
// If yes we get a z-space prior without touching the Onia settings at all.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <map>
using namespace Pythia8;

int main(int argc, char** argv) {
  int nEvent = (argc > 1) ? atoi(argv[1]) : 200000;
  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("SoftQCD:inelastic = on");
  // force the resonances to decay to mu+ mu-
  for (int id : {443, 100443, 553, 100553, 200553}) {
    pythia.readString(std::to_string(id) + ":onMode = off");
    pythia.readString(std::to_string(id) + ":onIfAny = 13");
  }
  if (!pythia.init()) { printf("INIT FAILED\n"); return 1; }

  std::map<int, long> counts;
  for (int i = 0; i < nEvent; ++i) {
    if (!pythia.next()) continue;
    for (int j = 0; j < pythia.event.size(); ++j) {
      int id = pythia.event[j].id();
      if (id == 443 || id == 100443 || id == 553 || id == 100553 || id == 200553)
        counts[id]++;
    }
  }
  printf("\n%9s %10s %14s\n", "state", "count", "per_event");
  for (auto& kv : counts)
    printf("%9d %10ld %14.6f\n", kv.first, kv.second, double(kv.second) / nEvent);
  if (counts.empty())
    printf("no quarkonium states found in %d minimum-bias events\n", nEvent);
  return 0;
}
