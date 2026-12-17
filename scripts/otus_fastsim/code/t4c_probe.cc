
// T4c probe: test Pythia settings for biased onia prior production.
// Usage: t4c_probe nEvents seed state settingsFile outCsv
// settingsFile: one "key = value" per line, applied verbatim.
// Output: CSV rows for accepted events with weight; summary to stdout as key=value lines.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <vector>
#include <algorithm>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 6) { printf("usage: %s nEvents seed state settingsFile outCsv\n", argv[0]); return 1; }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  int state   = atoi(argv[3]);
  const char* sf = argv[4];
  const char* out = argv[5];

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::to_string(seed));
  std::ifstream in(sf);
  if (!in) { printf("cannot open settings %s\n", sf); return 1; }
  std::string line;
  while (std::getline(in, line)) {
    // strip comments and whitespace
    size_t h = line.find('#');
    if (h != std::string::npos) line = line.substr(0, h);
    size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    size_t b = line.find_last_not_of(" \t\r\n");
    line = line.substr(a, b - a + 1);
    pythia.readString(line);
  }
  if (!pythia.init()) { printf("INIT_FAILED\n"); return 2; }

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,m_onium,weight\n");

  long nHas = 0, nTwo = 0, nAcc = 0;
  double wsum = 0., w2sum = 0., wmin = 1e300, wmax = -1e300;
  long id443 = 0, id100443 = 0, id553 = 0, id100553 = 0, id200553 = 0;
  long nAnyOnia = 0;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    double w = pythia.info.weight();
    wsum += w; w2sum += w*w; wmin = std::min(wmin, w); wmax = std::max(wmax, w);
    int iOnia = -1;
    for (int j = 1; j < pythia.event.size(); ++j) {
      int id = pythia.event[j].id();
      if (id == 443) ++id443;
      else if (id == 100443) ++id100443;
      else if (id == 553) ++id553;
      else if (id == 100553) ++id100553;
      else if (id == 200553) ++id200553;
      if (id == state && iOnia < 0) iOnia = j;
    }
    if (iOnia < 0) continue;
    ++nHas;
    Vec4 psum; int idx[2] = {-1,-1}, nmu = 0;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || std::abs(p.id()) != 13) continue;
      if (nmu < 2) idx[nmu] = j;
      psum += p.p(); ++nmu;
    }
    if (nmu != 2) continue;
    ++nTwo;
    const Particle& a = pythia.event[idx[0]];
    const Particle& b = pythia.event[idx[1]];
    double m = psum.mCalc();
    if (!std::isfinite(m)) continue;
    // storage cut (K4): both muons pT>2.5, |eta|<2.5
    if (!(a.pT() > 2.5 && std::abs(a.eta()) < 2.5 && b.pT() > 2.5 && std::abs(b.eta()) < 2.5)) continue;
    fprintf(f, "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d,%.6f,%.8g\n",
            m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(), (a.id()>0?1:-1),
            b.pT(), b.eta(), b.phi(), (b.id()>0?1:-1), pythia.event[iOnia].m(), w);
    ++nAcc;
  }
  fclose(f);
  printf("SUMMARY events=%d state=%d has=%ld two_mu=%ld stored=%ld\n", nEvents, state, nHas, nTwo, nAcc);
  printf("WEIGHTS sum=%.6g sumsq=%.6g min=%.6g max=%.6g\n", wsum, w2sum, wmin, wmax);
  printf("SIGMA sigmaGen=%.6g sigmaErr=%.6g\n", pythia.info.sigmaGen(), pythia.info.sigmaErr());
  printf("IDS 443=%ld 100443=%ld 553=%ld 100553=%ld 200553=%ld\n", id443, id100443, id553, id100553, id200553);
  return 0;
}
