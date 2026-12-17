// Probe (sandbox, 2026-11-27): J/psi "particle gun".  No production process is simulated: a J/psi is put into the
// event record with a transverse momentum, rapidity and azimuth drawn here, and PYTHIA only decays it to mu+ mu-
// with photon radiation (HadronLevel:QED), exactly the decay settings of jpsi_gen_v2.cc (JPG1).
// The output has the columns of jpsi_gen_v2.cc so that the same readers work; the weight column is 1.
//
// usage: jpsi_gun nEvents seed out.csv tag ptMin ptMax yMax qed
//   pT is drawn from dN/dpT ~ pT^-ptPow between ptMin and ptMax (optional ninth argument ptPow, default 1, which
//   is uniform in log(pT)), y uniformly in [-yMax, yMax], phi uniformly.
//   The J/psi mass is drawn by PYTHIA (ParticleData::mSel), as for any other J/psi.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 9) {
    printf("usage: %s nEvents seed out.csv tag ptMin ptMax yMax qed\n", argv[0]);
    return 1;
  }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];
  double ptMin = atof(argv[5]), ptMax = atof(argv[6]), yMax = atof(argv[7]);
  int qed     = atoi(argv[8]);
  double ptPow = (argc > 9) ? atof(argv[9]) : 1.0;
  // v2 (probe "spectrum from data"): three more optional arguments, and the J/psi's own pT and y BEFORE the decay
  // are stored.  Output is binary: 16 float32 per stored pair, in the order
  //   m, pt, y, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, m_onium, n_fsr_gamma, e_fsr_gamma_sum, pt_onium, y_onium
  // The random numbers are drawn exactly as in jpsi_gun.cc, so the same seed gives the same events.
  double muPtMin  = (argc > 10) ? atof(argv[10]) : 2.5;
  double muEtaMax = (argc > 11) ? atof(argv[11]) : 2.5;
  FILE* f = fopen(out, "wb");
  if (!f) { printf("cannot open %s\n", out); return 1; }

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::string(argv[2]));
  pythia.readString("ProcessLevel:all = off");
  pythia.readString("443:onMode = off");
  pythia.readString("443:onIfAny = 13");
  if (qed) pythia.readString("HadronLevel:QED = on");
  else     pythia.readString("HadronLevel:QED = off");
  if (!pythia.init()) { printf("GUN INIT FAILED\n"); return 2; }

  long nTwo = 0, nAcc = 0, nGammaTot = 0, nFail = 0;
  for (int i = 0; i < nEvents; ++i) {
    double u   = pythia.rndm.flat();
    double pt  = (std::abs(ptPow - 1.0) < 1e-12)
               ? ptMin * std::exp(u * std::log(ptMax / ptMin))
               : std::pow(std::pow(ptMin, 1.0 - ptPow) + u * (std::pow(ptMax, 1.0 - ptPow) - std::pow(ptMin, 1.0 - ptPow)), 1.0 / (1.0 - ptPow));
    double y   = (2. * pythia.rndm.flat() - 1.) * yMax;
    double phi = 2. * M_PI * pythia.rndm.flat();
    double mm  = pythia.particleData.mSel(443);
    double mt  = std::sqrt(mm * mm + pt * pt);
    pythia.event.reset();
    int iOnia = pythia.event.append(443, 1, 0, 0, pt * std::cos(phi), pt * std::sin(phi), mt * std::sinh(y), mt * std::cosh(y), mm);
    if (!pythia.next()) { ++nFail; continue; }
    Vec4 psum; int idx[2] = {-1, -1}, nmu = 0;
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
    int nGam = 0;
    double eGam = 0.;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || p.id() != 22) continue;
      ++nGam; eGam += p.e();           // the record holds only the J/psi and its descendants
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
  printf("BATCH %s seed=%d events=%d qed=%d failed=%ld two_mu=%ld stored=%ld ngamma_tot=%ld ptMin=%g ptMax=%g yMax=%g ptPow=%g\n",
         tag, seed, nEvents, qed, nFail, nTwo, nAcc, nGammaTot, ptMin, ptMax, yMax, ptPow);
  return 0;
}
