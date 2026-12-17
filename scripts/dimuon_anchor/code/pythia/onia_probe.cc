// Gate experiment: can Pythia 8.318 generate the dimuon resonances (z-space
// truth prior) that a z<->x unpaired transport would need?
//
// We need truth-level J/psi, psi(2S), Upsilon(1S) and Z -> mu+ mu- with a
// physical pT/y spectrum. Z is easy (WeakSingleBoson). Quarkonia need the Onia
// machinery. This program tries the settings, reports which ones Pythia accepts,
// and prints the reconstructed dimuon mass peak for each resonance.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>
#include <algorithm>
using namespace Pythia8;

struct Res { const char* name; int id; double m; };

static void tryRun(const Res& r, int nEvent, const std::vector<std::string>& extra,
                   bool weakBoson) {
  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowInfo = 0");
  pythia.readString("Next:numberShowProcess = 0");
  pythia.readString("Next:numberShowEvent = 0");
  if (weakBoson) {
    pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
    pythia.readString("23:onMode = off");
    pythia.readString("23:onIfAny = 13");
    pythia.readString("PhaseSpace:mHatMin = 60.");
    pythia.readString("PhaseSpace:mHatMax = 120.");
  } else {
    pythia.readString("BeamRemnants:primordialKT = on");
    for (const auto& s : extra) pythia.readString(s);
  }
  // force the resonance to decay to mu+ mu-
  pythia.readString(std::to_string(r.id) + ":onMode = off");
  pythia.readString(std::to_string(r.id) + ":onIfAny = 13");
  if (!pythia.init()) { printf("%-12s INIT FAILED\n", r.name); return; }

  int nRes = 0, nMuPair = 0;
  std::vector<double> masses;
  for (int i = 0; i < nEvent; ++i) {
    if (!pythia.next()) continue;
    bool hasRes = false;
    for (int j = 0; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == r.id) { hasRes = true; break; }
    if (hasRes) ++nRes;
    Vec4 psum; int nmu = 0;
    for (int j = 0; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || std::abs(p.id()) != 13) continue;
      psum += p.p(); ++nmu;
    }
    if (nmu == 2) { masses.push_back(psum.mCalc()); ++nMuPair; }
  }
  if (masses.empty()) {
    printf("%-12s res_frac=%.5f  no mu+mu- pairs (increase stats)\n",
           r.name, double(nRes) / nEvent);
    return;
  }
  std::sort(masses.begin(), masses.end());
  double med = masses[masses.size() / 2];
  size_t in = 0;
  for (double m : masses) if (std::abs(m - r.m) < 0.05 * r.m) ++in;
  printf("%-12s res_frac=%.5f  mu+mu- events=%zu  median_m=%.4f  "
         "frac_within_5pct=%.3f\n", r.name, double(nRes) / nEvent,
         masses.size(), med, double(in) / masses.size());
}

int main(int argc, char** argv) {
  int nEvent = (argc > 1) ? atoi(argv[1]) : 20000;
  printf("Pythia %g, %d events per resonance\n\n", (double)PYTHIA_VERSION, nEvent);

  Res jpsi{"J/psi", 443, 3.0969};
  Res psi2s{"psi(2S)", 100443, 3.6861};
  Res ups1s{"Ups(1S)", 553, 9.4603};
  Res z{"Z", 23, 91.1876};

  // quarkonium colour-singlet and octet 3S1 production
  std::vector<std::string> charm = {
      "Charmonium:gg2ccbar(3S1)[3S1(1)]g = on",
      "Charmonium:gg2ccbar(3S1)[3S1(8)]g = on",
      "Charmonium:qg2ccbar(3S1)[3S1(8)]q = on",
      "Charmonium:qqbar2ccbar(3S1)[3S1(8)]g = on",
  };
  std::vector<std::string> bottom = {
      "Bottomonium:gg2bbbar(3S1)[3S1(1)]g = on",
      "Bottomonium:gg2bbbar(3S1)[3S1(8)]g = on",
      "Bottomonium:qg2bbbar(3S1)[3S1(8)]q = on",
      "Bottomonium:qqbar2bbbar(3S1)[3S1(8)]g = on",
  };
  tryRun(jpsi, nEvent, charm, false);
  tryRun(psi2s, nEvent, charm, false);
  tryRun(ups1s, nEvent, bottom, false);
  tryRun(z, nEvent, {}, true);
  return 0;
}

