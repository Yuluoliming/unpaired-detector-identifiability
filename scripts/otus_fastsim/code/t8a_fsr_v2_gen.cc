// T8a U2: FSR-kernel prior generator (radiation-before / radiation-after muon pairs).
// Base: code/t4c_onia_bias_gen.cc (same Pythia configuration and settings-file
// handling).  Changes (per task book T8a §2 U2, R3-style minimal edit):
//   (1) no acceptance / storage cut at all: every event with a uniquely
//       identifiable radiation-before mu+mu- pair is stored;
//   (2) storage: onium four-momentum (m,pT,y,phi) of the *decaying* copy,
//       radiation-before muons (the onium daughters, Particle::iTopCopyId()),
//       radiation-after muons (final states, Particle::iBotCopyId() equals the
//       final index by construction), per-muon associated photon four-momentum
//       sums and multiplicities, a flag for photons not from the onium decay
//       chain (T4b recursive-mother definition), and the event weight
//       Info::weight();
//   (3) anomaly counters: events where the radiation-before pair cannot be
//       uniquely determined (no pair, >2 muons from the same boson, charge
//       mismatch, momentum non-conservation) are counted, not stored;
//   (4) Z mode (state 23): no Onia:all / forced 3S1 settings, hard-process
//       muon pair used as radiation-before pair.
// usage: t8a_fsr_v2_gen nEvents seed out.csv tag state settingsFile qed
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <algorithm>
using namespace Pythia8;

// class of a particle w.r.t. the decay chain:
// 0 = unrelated, 1 = from the decaying boson only, 2 = from top muon 1, 3 = from top muon 2
static void classifyChain(const Event& ev, int iBos, int t1, int t2, std::vector<unsigned char>& cls) {
  int n = ev.size();
  cls.assign(n, 0);
  if (iBos > 0 && iBos < n) cls[iBos] = 1;
  if (t1 > 0 && t1 < n) cls[t1] = 2;
  if (t2 > 0 && t2 < n) cls[t2] = 3;
  for (int j = 1; j < n; ++j) {
    if (cls[j] != 0) continue;
    int m1 = ev[j].mother1(), m2 = ev[j].mother2();
    int c = 0;
    if (m1 > 0 && m1 < n) c = cls[m1];
    if (m2 > 0 && m2 < n) c = std::max(c, (int)cls[m2]);
    // precedence: muon ancestry wins over boson-only ancestry
    if (c == 1) {
      // keep 1 unless a muon ancestor applies (cannot: muon ancestors have cls 2/3)
    }
    cls[j] = (unsigned char)c;
  }
}

int main(int argc, char** argv) {
  if (argc < 8) {
    printf("usage: %s nEvents seed out.csv tag state settingsFile qed\n", argv[0]);
    return 1;
  }
  int nEvents = atoi(argv[1]);
  int seed    = atoi(argv[2]);
  const char* out = argv[3];
  const char* tag = argv[4];
  int state   = atoi(argv[5]);
  const char* sf = argv[6];
  int qed     = atoi(argv[7]);
  const char* srcname = (state == 443) ? "jpsi"
                      : (state == 100443) ? "psi2s"
                      : (state == 553) ? "ups1s"
                      : (state == 23) ? "z" : "unknown";
  bool zMode = (state == 23);
  // The Z sample is mediated by the gamma*/Z0 system: Pythia labels the
  // s-channel mediator 23 (Z) or 22 (photon).  Both are accepted in Z mode.
  auto isBos = [&](int id) { return id == state || (zMode && id == 22); };

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,weight,onia_m,onia_pt,onia_y,onia_phi,"
             "b1_m,b1_pt,b1_y,b1_phi,b2_m,b2_pt,b2_y,b2_phi,"
             "a1_m,a1_pt,a1_y,a1_phi,a2_m,a2_pt,a2_y,a2_phi,"
             "ng1,g1_e,g1_px,g1_py,g1_pz,ng2,g2_e,g2_px,g2_py,g2_pz,"
             "ngam_decaychain,ngam_other,flag_other_qed,n_extra_mu,n_onia,n_hard_cand\n");

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("Random:setSeed = on");
  pythia.readString("Random:seed = " + std::string(argv[2]));
  if (!zMode) {
    pythia.readString("Onia:all(3S1) = on");
    const int Q_ID[4] = {443, 100443, 553, 100553};
    for (int i = 0; i < 4; ++i) {
      pythia.readString(std::to_string(Q_ID[i]) + ":onMode = off");
      pythia.readString(std::to_string(Q_ID[i]) + ":onIfAny = 13");
    }
  }
  if (qed) pythia.readString("HadronLevel:QED = on");
  else     pythia.readString("HadronLevel:QED = off");
  std::ifstream in(sf);
  if (!in) { printf("cannot open settings %s\n", sf); return 1; }
  std::string line;
  while (std::getline(in, line)) {
    size_t h = line.find('#');
    if (h != std::string::npos) line = line.substr(0, h);
    size_t a = line.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) continue;
    size_t b = line.find_last_not_of(" \t\r\n");
    line = line.substr(a, b - a + 1);
    if (!pythia.readString(line)) printf("SETTINGS_LINE_REJECTED %s\n", line.c_str());
  }
  if (!pythia.init()) { printf("INIT FAILED\n"); return 2; }

  long nHas = 0, nStored = 0, nNoPair = 0, nMultiPair = 0, nCharge = 0, nMomentum = 0, nNonFinite = 0, nMultiHard = 0;
  long nExtraMuEvents = 0, nOtherQED = 0;
  double sumW = 0., sumW2 = 0.;
  std::vector<unsigned char> cls;
  std::vector<int> finMu;
  for (int i = 0; i < nEvents; ++i) {
    if (!pythia.next()) continue;
    ++nHas;
    finMu.clear();
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (p.isFinal() && std::abs(p.id()) == 13) finMu.push_back(j);
    }
    // Classify the final muons by the decaying boson that produced them: the
    // mother of a muon's top copy (Particle::iTopCopyId) is the decaying copy
    // of the 3S1 state (or of the Z).  The primary boson is the one whose copy
    // chain reaches a hard-process entry (status -23); further bosons from the
    // parton shower or double-onium production are extra particles of the
    // event (their muons are counted in n_extra_mu), and two hard-process
    // bosons make the record unassignable (multi_hard).
    struct Cand { int bos, n, top[4], mu[4]; };
    std::vector<Cand> cands;
    for (size_t k = 0; k < finMu.size(); ++k) {
      const Particle& p = pythia.event[finMu[k]];
      int t = p.iTopCopyId();
      int m = -1;
      if (t > 0) {
        int m1 = pythia.event[t].mother1(), m2 = pythia.event[t].mother2();
        if (m1 > 0 && isBos(pythia.event[m1].id())) m = m1;
        else if (m2 > 0 && isBos(pythia.event[m2].id())) m = m2;
      }
      if (m < 0) continue;
      int ic = -1;
      for (size_t c = 0; c < cands.size(); ++c) if (cands[c].bos == m) ic = (int)c;
      if (ic < 0) {
        Cand c; c.bos = m; c.n = 0;
        for (int q = 0; q < 4; ++q) { c.top[q] = -1; c.mu[q] = -1; }
        cands.push_back(c);
        ic = (int)cands.size() - 1;
      }
      if (cands[ic].n < 4) { cands[ic].top[cands[ic].n] = t; cands[ic].mu[cands[ic].n] = finMu[k]; }
      ++cands[ic].n;
    }
    int nOnia = 0, nHardCand = 0, iPrim = -1;
    for (int j = 1; j < pythia.event.size(); ++j)
      if (pythia.event[j].id() == state) ++nOnia;
    for (size_t c = 0; c < cands.size(); ++c) {
      // hard-process ancestry: walk up the mother chain (carbon copies, the
      // colour-octet ccbar/bbbar state of the NRQCD production, or the Z/gamma*
      // mediator) until an entry with hard-process status (-22: s-channel
      // mediator, -23: hard-process particle) is reached.
      int cur = cands[c].bos; bool hard = false;
      for (int step = 0; step < 300 && cur > 0; ++step) {
        int st = pythia.event[cur].status();
        if (st == -22 || st == -23) { hard = true; break; }
        cur = pythia.event[cur].mother1();
      }
      if (hard) { if (nHardCand == 0) iPrim = (int)c; ++nHardCand; }
    }
    if (iPrim < 0) { ++nNoPair; continue; }
    if (cands[iPrim].n != 2) { ++nMultiPair; continue; }
    if (nHardCand > 1) ++nMultiHard;   // stored with n_hard_cand = 2, flagged
    int iBos = cands[iPrim].bos;
    int iTop[2] = {cands[iPrim].top[0], cands[iPrim].top[1]};
    int iMu[2]  = {cands[iPrim].mu[0],  cands[iPrim].mu[1]};
    int nExtra = (int)finMu.size() - 2;
    if (nExtra < 0) nExtra = 0;
    if (nExtra > 0) ++nExtraMuEvents;
    const Particle& p1 = pythia.event[iMu[0]];
    const Particle& p2 = pythia.event[iMu[1]];
    if (p1.id() == p2.id()) { ++nCharge; continue; }
    // order: mu+ (id 13) first
    int iu = (p1.id() > 0) ? 0 : 1;
    int iA = iMu[iu], iB = iMu[1 - iu], iTA = iTop[iu], iTB = iTop[1 - iu];
    const Particle& onia = pythia.event[iBos];
    const Particle& bA = pythia.event[iTA];
    const Particle& bB = pythia.event[iTB];
    const Particle& aA = pythia.event[iA];
    const Particle& aB = pythia.event[iB];
    // momentum conservation: p_before1 + p_before2 == p_boson
    Vec4 sumB = bA.p() + bB.p();
    Vec4 dP = sumB - onia.p();
    double dev = std::abs(dP.e()) + dP.pAbs();
    if (!(dev < 1e-6 * (1.0 + std::abs(onia.e())))) { ++nMomentum; continue; }
    double w = pythia.info.weight();
    // photon association via chain classes
    classifyChain(pythia.event, iBos, iTA, iTB, cls);
    int ng[2] = {0, 0}, ngDecay = 0, ngOther = 0;
    Vec4 g[2];
    bool otherQED = false;
    for (int j = 1; j < pythia.event.size(); ++j) {
      const Particle& p = pythia.event[j];
      if (!p.isFinal() || p.id() != 22) continue;
      unsigned char c = cls[j];
      if (c == 2) { ++ng[0]; g[0] += p.p(); ++ngDecay; }
      else if (c == 3) { ++ng[1]; g[1] += p.p(); ++ngDecay; }
      else if (c == 1) { ++ngDecay; }
      else { ++ngOther; otherQED = true; }
    }
    if (otherQED) ++nOtherQED;
    // finite check
    if (!(std::isfinite(onia.m()) && std::isfinite(onia.pT()) && std::isfinite(onia.y()) &&
          std::isfinite(aA.pT()) && std::isfinite(aB.pT()) && std::isfinite(w))) { ++nNonFinite; continue; }
    fprintf(f, "%s,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
               "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
               "%d,%.9g,%.9g,%.9g,%.9g,%d,%.9g,%.9g,%.9g,%.9g,%d,%d,%d,%d,%d,%d\n",
            srcname, w,
            onia.m(), onia.pT(), onia.y(), onia.phi(),
            bA.m(), bA.pT(), bA.y(), bA.phi(),
            bB.m(), bB.pT(), bB.y(), bB.phi(),
            aA.m(), aA.pT(), aA.y(), aA.phi(),
            aB.m(), aB.pT(), aB.y(), aB.phi(),
            ng[0], g[0].e(), g[0].px(), g[0].py(), g[0].pz(),
            ng[1], g[1].e(), g[1].px(), g[1].py(), g[1].pz(),
            ngDecay, ngOther, (int)otherQED, nExtra, nOnia, nHardCand);
    sumW += w; sumW2 += w * w;
    ++nStored;
  }
  fclose(f);
  printf("BATCH %s seed=%d events=%d state=%d qed=%d has=%ld stored=%ld no_pair=%ld multi_pair=%ld charge=%ld momentum=%ld nonfinite=%ld multi_hard=%ld extra_mu_ev=%ld other_qed_ev=%ld sumw=%.10g sumw2=%.10g sigmaGen=%.10g sigmaErr=%.10g\n",
         tag, seed, nEvents, state, qed, nHas, nStored, nNoPair, nMultiPair, nCharge, nMomentum, nNonFinite, nMultiHard,
         nExtraMuEvents, nOtherQED, sumW, sumW2, pythia.info.sigmaGen(), pythia.info.sigmaErr());
  return 0;
}
