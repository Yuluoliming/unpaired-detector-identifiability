// Smoke test: generate Z -> mu+ mu- with QED final-state radiation in Pythia8
// and report the dimuon mass distribution. Purpose: prove that the physics
// prior (including the FSR tail that belongs to the TRUTH distribution, not to
// the detector response) can be generated locally.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

using namespace Pythia8;

int main(int argc, char** argv) {
  int nEvent = (argc > 1) ? atoi(argv[1]) : 2000;
  Pythia pythia;
  pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
  pythia.readString("23:onMode = off");
  pythia.readString("23:onIfAny = 13");          // Z -> mu+ mu-
  pythia.readString("PhaseSpace:mHatMin = 60.");
  pythia.readString("PhaseSpace:mHatMax = 120.");
  pythia.readString("TimeShower:QEDshowerByL = on");   // photon FSR off muons
  pythia.readString("Print:quiet = on");
  if (!pythia.init()) { printf("PYTHIA INIT FAILED\n"); return 1; }

  std::vector<double> masses;
  int nWithPhoton = 0;
  for (int i = 0; i < nEvent; ++i) {
    if (!pythia.next()) continue;
    Vec4 psum;
    int nmu = 0, nphot = 0;
    for (int j = 0; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal()) continue;
      if (std::abs(p.id()) == 13) { psum += p.p(); ++nmu; }
      if (p.id() == 22) ++nphot;
    }
    if (nmu < 2) continue;
    masses.push_back(psum.mCalc());
    if (nphot > 0) ++nWithPhoton;
  }
  if (masses.empty()) { printf("NO EVENTS\n"); return 2; }

  double sum = 0.0;
  for (double m : masses) sum += m;
  double mean = sum / masses.size();
  double var = 0.0;
  for (double m : masses) var += (m - mean) * (m - mean);
  var /= (masses.size() - 1);
  std::sort(masses.begin(), masses.end());
  size_t nLow = 0;
  for (double m : masses) if (m < 85.0) ++nLow;

  printf("events_generated = %zu\n", masses.size());
  printf("mass_mean_GeV    = %.3f\n", mean);
  printf("mass_rms_GeV     = %.3f\n", std::sqrt(var));
  printf("mass_median_GeV  = %.3f\n", masses[masses.size() / 2]);
  printf("frac_mass_below_85GeV = %.4f\n", double(nLow) / masses.size());
  printf("frac_events_with_final_state_photon = %.4f\n",
         double(nWithPhoton) / masses.size());
  printf("OK\n");
  return 0;
}
