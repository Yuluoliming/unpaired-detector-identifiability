// PROBE 2026-12-03 (sandbox): ZTG1-r generator task_book/ZTG1r_payload/z_pythia_v3.cc with the boson id 23 -> 32 (Z-prime) only; the row format (22 float32) is unchanged.
// Task ZTG1-r (2026-11-28), payload: z_pythia_v2.cc of ZTG1 with six more numbers per event, the two muons as the
// Z decays into them (before radiation), which fix the decay angles.  22 float32 per stored pair: the 16 of v2, then
// pt, eta, phi of the NEGATIVE muon and pt, eta, phi of the POSITIVE muon before radiation.  DIFFERENCE TO v2: q1 and q2
// are the charges here (v2 wrote the sign of the PDG code, which is minus the charge).
//
// usage: z_pythia_v3 nEvents seed out.bin tag settingsFile [muPtMin=3.5] [muEtaMax=2.4]
// Output: 16 float32 per stored pair, in the order of jpsi_gun_v2.cc, so that the same readers work:
//   m, pt, y, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2, m_boson, n_fsr_gamma, e_fsr_gamma_sum, pt_boson, y_boson
// where m, pt, y and the two muons are AFTER radiation, and m_boson, pt_boson, y_boson are those of the last copy
// of the Z / gamma* in the event record, i.e. before the decay and its radiation.
// The random numbers are used by PYTHIA only, so the same seed and settings give the same events as
// scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc (checked in check_z_v1.py).
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

int main(int argc, char** argv) {
  if (argc < 6) {
    printf("usage: %s nEvents seed out.bin tag settingsFile [muPtMin] [muEtaMax]\n", argv[0]);
    return 1;
  }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];
  double muPtMin  = (argc > 6) ? atof(argv[6]) : 3.5;
  double muEtaMax = (argc > 7) ? atof(argv[7]) : 2.4;
  FILE* f = fopen(out, "wb");
  if (!f) { printf("cannot open %s\n", out); return 1; }

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::string(argv[2]));
  pythia.readFile(argv[5]);
  pythia.readString("HadronLevel:QED = on");      // as the earlier generator with qed = 1; no effect when hadronisation is off
  if (!pythia.init()) { printf("Z INIT FAILED\n"); return 2; }

  long nFail = 0, nNoZ = 0, nBadDecay = 0, nStored = 0, nGammaTot = 0, nMismatch = 0;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) { ++nFail; continue; }
    Event& ev = pythia.event;
    int iB = -1;
    for (int j = ev.size() - 1; j > 0; --j) if (ev[j].id() == 32) { iB = j; break; }
    if (iB < 0) { ++nNoZ; continue; }
    int d1 = ev[iB].daughter1(), d2 = ev[iB].daughter2();
    if (d1 <= 0 || d2 <= 0 || ev[d1].idAbs() != 13 || ev[d2].idAbs() != 13 || ev[d1].id() == ev[d2].id()) { ++nBadDecay; continue; }
    const Particle& a = ev[ev[d1].iBotCopyId()];
    const Particle& b = ev[ev[d2].iBotCopyId()];
    if (!a.isFinal() || !b.isFinal()) { ++nBadDecay; continue; }
    int nGam = 0;
    double eGam = 0.;
    for (int j = iB + 1; j < ev.size(); ++j) {
      if (!ev[j].isFinal() || ev[j].id() != 22) continue;
      if (ev[j].isAncestor(iB)) { ++nGam; eGam += ev[j].e(); }
    }
    // v2: count (and keep) events in which the two muons and the photons counted above do not add up to the boson,
    // for example when a radiated photon has itself split.  The earlier generator dropped these events.
    Vec4 psum = a.p() + b.p();
    if (std::abs(ev[iB].e() - psum.e() - eGam) > 1e-3 * ev[iB].e()) ++nMismatch;
    if (!(a.pT() > muPtMin && std::abs(a.eta()) < muEtaMax && b.pT() > muPtMin && std::abs(b.eta()) < muEtaMax)) continue;
    const Particle& bm = (ev[d1].id() > 0) ? ev[d1] : ev[d2];   // id 13: the negative muon
    const Particle& bp = (ev[d1].id() > 0) ? ev[d2] : ev[d1];
    float rec[22] = {(float)psum.mCalc(), (float)psum.pT(), (float)psum.rap(), (float)a.pT(), (float)a.eta(), (float)a.phi(),
                     (float)(a.id() > 0 ? -1 : 1), (float)b.pT(), (float)b.eta(), (float)b.phi(),
                     (float)(b.id() > 0 ? -1 : 1), (float)ev[iB].m(), (float)nGam, (float)eGam,
                     (float)ev[iB].pT(), (float)ev[iB].y(),
                     (float)bm.pT(), (float)bm.eta(), (float)bm.phi(), (float)bp.pT(), (float)bp.eta(), (float)bp.phi()};
    fwrite(rec, sizeof(float), 22, f);
    ++nStored; nGammaTot += nGam;
  }
  fclose(f);
  printf("BATCH %s seed=%d events=%d failed=%ld no_boson=%ld bad_decay=%ld stored=%ld ngamma_tot=%ld mismatch=%ld muPtMin=%g muEtaMax=%g xsec_mb=%.6e\n",
         tag, seed, nEvents, nFail, nNoZ, nBadDecay, nStored, nGammaTot, nMismatch, muPtMin, muEtaMax, pythia.info.sigmaGen());
  return 0;
}
