// Why did the quarkonium production init fail? And what yield do the dedicated
// Charmonium:/Bottomonium: processes actually give?
//
// The XML documentation lists them (OniaProcesses.xml, Bottomonium:gg2bbbar...),
// so the keys exist in 8.318. The earlier probe suppressed Pythia's messages
// with Print:quiet and only printed "INIT FAILED" without the reason.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
using namespace Pythia8;

static void try_config(const char* name, std::vector<std::string> lines,
                       int nEvent) {
  Pythia pythia;
  // NOT quiet: we want Pythia's own diagnosis if init fails.
  pythia.readString("Next:numberShowInfo = 0");
  pythia.readString("Next:numberShowProcess = 0");
  pythia.readString("Next:numberShowEvent = 0");
  for (auto& l : lines) pythia.readString(l);
  for (int id : {443, 100443, 553, 100553}) {
    pythia.readString(std::to_string(id) + ":onMode = off");
    pythia.readString(std::to_string(id) + ":onIfAny = 13");
  }
  printf("\n########## %s ##########\n", name);
  if (!pythia.init()) { printf("   -> INIT FAILED (reason printed above)\n"); return; }
  long njpsi = 0, nups = 0, npairs = 0;
  for (int i = 0; i < nEvent; ++i) {
    if (!pythia.next()) continue;
    bool j = false, u = false;
    for (int k = 0; k < pythia.event.size(); ++k) {
      int id = pythia.event[k].id();
      if (id == 443) j = true;
      if (id == 553) u = true;
    }
    if (j) ++njpsi;
    if (u) ++nups;
    Vec4 p; int nmu = 0;
    for (int k = 0; k < pythia.event.size(); ++k) {
      const Particle& q = pythia.event[k];
      if (!q.isFinal() || std::abs(q.id()) != 13) continue;
      p += q.p(); ++nmu;
    }
    if (nmu == 2) ++npairs;
  }
  printf("   -> J/psi per event %.4f   Upsilon(1S) per event %.4f   "
         "mu+mu- pairs per event %.4f\n",
         double(njpsi) / nEvent, double(nups) / nEvent, double(npairs) / nEvent);
}

int main(int argc, char** argv) {
  int n = (argc > 1) ? atoi(argv[1]) : 20000;
  printf("Pythia %g, %d events per configuration\n", (double)PYTHIA_VERSION, n);

  try_config("A: Charmonium:all(3S1) alone", {"Charmonium:all(3S1) = on"}, n);
  try_config("B: Charmonium:all(3S1) + SoftQCD:inelastic",
             {"Charmonium:all(3S1) = on", "SoftQCD:inelastic = on"}, n);
  try_config("C: Charmonium:gg2ccbar(3S1)[3S1(1)]g + SoftQCD",
             {"Charmonium:gg2ccbar(3S1)[3S1(1)]g = on",
              "SoftQCD:inelastic = on"}, n);
  try_config("D: Bottomonium:all(3S1) + SoftQCD:inelastic",
             {"Bottomonium:all(3S1) = on", "SoftQCD:inelastic = on"}, n);
  try_config("E: baseline SoftQCD:inelastic only", {"SoftQCD:inelastic = on"}, n);
  return 0;
}
