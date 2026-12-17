// Test the CORRECT dedicated quarkonium-production keys in Pythia 8.3.
// The XML documentation (OniaProcesses.xml) lists Onia:all(3S1) etc. An earlier
// probe used Charmonium:all(3S1), which is not a setting in 8.318, and concluded
// wrongly that no dedicated production exists.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
using namespace Pythia8;

static void run(const char* name, std::vector<std::string> cfg, int n) {
  Pythia pythia;
  pythia.readString("Next:numberShowInfo = 0");
  pythia.readString("Next:numberShowProcess = 0");
  pythia.readString("Next:numberShowEvent = 0");
  for (auto& s : cfg) pythia.readString(s);
  for (int id : {443, 100443, 553, 100553}) {
    pythia.readString(std::to_string(id) + ":onMode = off");
    pythia.readString(std::to_string(id) + ":onIfAny = 13");
  }
  printf("\n##### %s #####\n", name);
  if (!pythia.init()) { printf("  INIT FAILED\n"); return; }
  long nj = 0, nu = 0, npair = 0;
  for (int i = 0; i < n; ++i) {
    if (!pythia.next()) continue;
    bool j = false, u = false;
    for (int k = 0; k < pythia.event.size(); ++k) {
      int id = pythia.event[k].id();
      if (id == 443) j = true;
      if (id == 553) u = true;
    }
    if (j) ++nj;
    if (u) ++nu;
    int nmu = 0;
    for (int k = 0; k < pythia.event.size(); ++k) {
      const Particle& q = pythia.event[k];
      if (q.isFinal() && std::abs(q.id()) == 13) ++nmu;
    }
    if (nmu == 2) ++npair;
  }
  printf("  J/psi/evt %.4f   Upsilon(1S)/evt %.4f   mu+mu-/evt %.4f\n",
         double(nj) / n, double(nu) / n, double(npair) / n);
}

int main(int argc, char** argv) {
  int n = (argc > 1) ? atoi(argv[1]) : 20000;
  printf("Pythia %g, %d events per configuration\n", (double)PYTHIA_VERSION, n);
  run("Onia:all(3S1) alone", {"Onia:all(3S1) = on"}, n);
  run("Onia:all(3S1) + SoftQCD:inelastic",
      {"Onia:all(3S1) = on", "SoftQCD:inelastic = on"}, n);
  run("Charmonium:all(3S1) direct + states list",
      {"Charmonium:states(3S1) = 443 100443",
       "Charmonium:gg2ccbar(3S1)[3S1(1)]g = on",
       "SoftQCD:inelastic = on"}, n);
  run("Bottomonium:gg2bbbar(3S1)[3S1(1)]g + states list",
      {"Bottomonium:states(3S1) = 553 100553",
       "Bottomonium:gg2bbbar(3S1)[3S1(1)]g = on",
       "SoftQCD:inelastic = on"}, n);
  return 0;
}
