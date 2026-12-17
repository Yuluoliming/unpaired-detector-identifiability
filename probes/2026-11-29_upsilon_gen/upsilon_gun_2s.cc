// Probe (2026-11-29): Upsilon(2S) "particle gun", the psi(2S) gun of probes/2026-11-29_psi2s_gun/psi2s_gun.cc
// with the inserted onium changed from 100443 to 100553.  Nothing else is changed except the decay setup, which
// is what this probe checks: whether 100553 has a mu+ mu- channel that onIfAny = 13 selects, and what the
// sampled mass is against the PDG pole 9.4603 GeV.
//
// usage: upsilon_gun nEvents seed out.bin tag ptMin ptMax yMax qed [ptPow] [muPtMin] [muEtaMax] [variant]
//   variant 0: 100553:onMode = off ; 100553:onIfAny = 13         (the J/psi recipe, unchanged)
//   variant 1: the same, plus 100553:addChannel = 1 1.0 0 13 -13 (forced mu+ mu- channel)
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 9) {
    printf("usage: %s nEvents seed out.bin tag ptMin ptMax yMax qed [ptPow] [muPtMin] [muEtaMax] [variant]\n", argv[0]);
    return 1;
  }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];
  double ptMin = atof(argv[5]), ptMax = atof(argv[6]), yMax = atof(argv[7]);
  int qed     = atoi(argv[8]);
  double ptPow = (argc > 9) ? atof(argv[9]) : 1.0;
  double muPtMin  = (argc > 10) ? atof(argv[10]) : 2.5;
  double muEtaMax = (argc > 11) ? atof(argv[11]) : 2.5;
  int variant = (argc > 12) ? atoi(argv[12]) : 0;

  FILE* f = fopen(out, "wb");
  if (!f) { printf("cannot open %s\n", out); return 1; }

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::string(argv[2]));
  pythia.readString("ProcessLevel:all = off");
  pythia.readString("100553:onMode = off");
  pythia.readString("100553:onIfAny = 13");
  if (variant == 1) pythia.readString("100553:addChannel = 1 1.0 0 13 -13");
  if (qed) pythia.readString("HadronLevel:QED = on");
  else     pythia.readString("HadronLevel:QED = off");
  if (!pythia.init()) { printf("GUN INIT FAILED\n"); return 2; }
  printf("INFO mSel(100553)=%.6f m0(100553)=%.6f mWidth(100553)=%.6f variant=%d\n",
         pythia.particleData.mSel(100553), pythia.particleData.m0(100553),
         pythia.particleData.mWidth(100553), variant);

  long nTwo = 0, nAcc = 0, nGammaTot = 0, nFail = 0, nNotTwo = 0;
  for (int i = 0; i < nEvents; ++i) {
    double u   = pythia.rndm.flat();
    double pt  = (std::abs(ptPow - 1.0) < 1e-12)
               ? ptMin * std::exp(u * std::log(ptMax / ptMin))
               : std::pow(std::pow(ptMin, 1.0 - ptPow) + u * (std::pow(ptMax, 1.0 - ptPow) - std::pow(ptMin, 1.0 - ptPow)), 1.0 / (1.0 - ptPow));
    double y   = (2. * pythia.rndm.flat() - 1.) * yMax;
    double phi = 2. * M_PI * pythia.rndm.flat();
    double mm  = pythia.particleData.mSel(100553);
    double mt  = std::sqrt(mm * mm + pt * pt);
    pythia.event.reset();
    int iOnia = pythia.event.append(100553, 1, 0, 0, pt * std::cos(phi), pt * std::sin(phi), mt * std::sinh(y), mt * std::cosh(y), mm);
    if (!pythia.next()) { ++nFail; continue; }
    Vec4 psum; int idx[2] = {-1, -1}, nmu = 0;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || std::abs(p.id()) != 13) continue;
      if (nmu < 2) idx[nmu] = j;
      psum += p.p(); ++nmu;
    }
    if (nmu != 2) { ++nNotTwo; continue; }
    ++nTwo;
    const Particle& a = pythia.event[idx[0]];
    const Particle& b = pythia.event[idx[1]];
    double m = psum.mCalc();
    if (!std::isfinite(m)) continue;
    int nGam = 0;
    double eGam = 0.;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || p.id() != 22) continue;
      ++nGam; eGam += p.e();
    }
    if (!(a.pT() > muPtMin && std::abs(a.eta()) < muEtaMax &&
          b.pT() > muPtMin && std::abs(b.eta()) < muEtaMax)) continue;
    float rec[16] = {(float)m, (float)psum.pT(), (float)psum.rap(), (float)a.pT(), (float)a.eta(), (float)a.phi(),
                     (float)(a.id() > 0 ? 1 : -1), (float)b.pT(), (float)b.eta(), (float)b.phi(),
                     (float)(b.id() > 0 ? 1 : -1), (float)pythia.event[iOnia].m(), (float)nGam, (float)eGam,
                     (float)pt, (float)y};
    fwrite(rec, sizeof(float), 16, f);
    ++nAcc; nGammaTot += nGam;
  }
  fclose(f);
  printf("BATCH %s seed=%d events=%d variant=%d qed=%d failed=%ld not_two_mu=%ld two_mu=%ld stored=%ld ngamma_tot=%ld ptMin=%g ptMax=%g yMax=%g ptPow=%g\n",
         tag, seed, nEvents, variant, qed, nFail, nNotTwo, nTwo, nAcc, nGammaTot, ptMin, ptMax, yMax, ptPow);
  return 0;
}
