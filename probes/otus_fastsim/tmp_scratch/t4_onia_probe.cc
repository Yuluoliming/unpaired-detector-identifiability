#include "Pythia8/Pythia.h"
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>
#include <cmath>
using namespace Pythia8;

static void showFlag(Pythia& p, const char* k) {
  try { printf("FLAG %-36s = %s\n", k, p.settings.flag(k) ? "on" : "off"); }
  catch (...) { printf("FLAG %-36s = <err>\n", k); }
}
static void showMode(Pythia& p, const char* k) {
  try { printf("MODE %-36s = %d\n", k, p.settings.mode(k)); }
  catch (...) { printf("MODE %-36s = <err>\n", k); }
}
static void showParm(Pythia& p, const char* k) {
  try { printf("PARM %-36s = %g\n", k, p.settings.parm(k)); }
  catch (...) { printf("PARM %-36s = <err>\n", k); }
}

int main(int argc, char** argv) {
  int nEv = (argc > 1) ? atoi(argv[1]) : 100;
  printf("PYTHIA_VERSION %g\n", PYTHIA_VERSION);
  {
    Pythia pythia;
    showFlag(pythia, "TimeShower:QEDshowerByL");
    showFlag(pythia, "TimeShower:QEDshowerByQ");
    showFlag(pythia, "TimeShower:QEDshowerByOther");
    showFlag(pythia, "SpaceShower:QEDshowerByL");
    showFlag(pythia, "SpaceShower:QEDshowerByQ");
    showFlag(pythia, "PartonLevel:FSR");
    showFlag(pythia, "PartonLevel:ISR");
    showFlag(pythia, "PartonLevel:MPI");
    showFlag(pythia, "HadronLevel:all");
    showMode(pythia, "Random:seed");
    showMode(pythia, "Random:useRandomSeed");
    showParm(pythia, "PhaseSpace:pTHatMin");
    showParm(pythia, "PhaseSpace:mHatMin");
    showParm(pythia, "PhaseSpace:mHatMax");
    showFlag(pythia, "Onia:all(3S1)");
    showFlag(pythia, "SoftQCD:inelastic");
    showMode(pythia, "Beams:idA");
    showMode(pythia, "Beams:idB");
    showParm(pythia, "Beams:eCM");
  }
  // physics test: exact zprior_v2 onia block, nEv events
  {
    Pythia pythia;
    pythia.readString("Print:quiet = on");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Onia:all(3S1) = on");
    int ids[4] = {443, 100443, 553, 100553};
    for (int i = 0; i < 4; ++i) {
      pythia.readString(std::to_string(ids[i]) + ":onMode = off");
      pythia.readString(std::to_string(ids[i]) + ":onIfAny = 13");
    }
    if (!pythia.init()) { printf("INIT FAILED\n"); return 1; }
    clock_t t0 = clock();
    long nOnia = 0, nMuMu = 0, n4[4] = {0,0,0,0};
    double msum[4] = {0,0,0,0};
    for (int i = 0; i < nEv; ++i) {
      if (!pythia.next()) continue;
      int nmu = 0;
      bool has[4] = {false,false,false,false};
      for (int j = 0; j < pythia.event.size(); ++j) {
        const Particle& p = pythia.event[j];
        for (int s = 0; s < 4; ++s) if (p.id() == ids[s]) has[s] = true;
        if (p.isFinal() && std::abs(p.id()) == 13) ++nmu;
      }
      if (nmu == 2) ++nMuMu;
      for (int s = 0; s < 4; ++s) if (has[s]) ++n4[s];
    }
    double dt = double(clock() - t0) / CLOCKS_PER_SEC;
    printf("TEST nEv=%d oniaAny=%ld muMuPairs=%ld\n", nEv, nOnia, nMuMu);
    const char* nm[4] = {"jpsi","psi2s","ups1s","ups2s"};
    for (int s = 0; s < 4; ++s) printf("TEST %-7s %ld\n", nm[s], n4[s]);
    printf("TEST wall_seconds=%.2f  events_per_sec=%.1f\n", dt, nEv / (dt > 0 ? dt : 1));
  }
  return 0;
}