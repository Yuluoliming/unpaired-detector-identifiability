// Physics-prior production, v3: v2 with QED radiation on the muons.
//
// WHAT WAS WRONG BEFORE
//   v1 used SoftQCD:inelastic, where J/psi appears at 1.35e-3 per event, so one
//   J/psi costs 742 events (1011 events/s -> 1.36 J/psi/s, ~11 h for 40M).
//   The dedicated key is Onia:all(3S1): measured 0.8465 J/psi per event and
//   0.96 mu+mu- pairs per event, a factor 628 improvement.
//   (An earlier probe used Charmonium:all(3S1), which is not a setting in 8.318,
//   and wrongly concluded that no dedicated production existed.)
//
// SOURCES
//   jpsi, psi2s, ups1s, ups2s : Onia:all(3S1) with forced mu+ mu- decays
//   z                         : WeakSingleBoson:ffbar2gmZ, mHat 60-120
//
// Output CSV: source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,pstar_pre,pstar_post1,pstar_post2,e_gamma,n_gamma
// v3 changes relative to v2: (1) HadronLevel:QED = on for the onia sample;
// (2) radiation columns. The pre-radiation muon is the onium daughter; the
// post-radiation muon is its final copy. Both momenta and the photon energies
// are evaluated in the onium rest frame.
#include "Pythia8/Pythia.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace Pythia8;

static const int Q_ID[4] = {443, 100443, 553, 100553};
static const char* Q_NAME[4] = {"jpsi", "psi2s", "ups1s", "ups2s"};

static void forceMuMu(Pythia& p, int id) {
  p.readString(std::to_string(id) + ":onMode = off");
  p.readString(std::to_string(id) + ":onIfAny = 13");
}

// Follow the decay chain of one pre-radiation muon to its final copy.
static int finalMuon(const Event& ev, int idx) {
  if (ev[idx].isFinal() && std::abs(ev[idx].id()) == 13) return idx;
  for (int d = ev[idx].daughter1(); d > 0 && d <= ev[idx].daughter2(); ++d) {
    int r = finalMuon(ev, d);
    if (r >= 0) return r;
  }
  return -1;
}

// Sum final photons emitted anywhere below this particle, in the frame given
// by `frame` (the onium four-momentum).
static void sumGamma(const Event& ev, int idx, const Vec4& frame,
                     double& e, int& n) {
  if (ev[idx].id() == 22 && ev[idx].isFinal()) {
    Vec4 q = ev[idx].p();
    q.bstback(frame);
    e += q.e();
    ++n;
  }
  for (int d = ev[idx].daughter1(); d > 0 && d <= ev[idx].daughter2(); ++d)
    sumGamma(ev, d, frame, e, n);
}

static double pstar(const Vec4& p, const Vec4& frame) {
  Vec4 q = p;
  q.bstback(frame);
  return std::sqrt(q.px()*q.px() + q.py()*q.py() + q.pz()*q.pz());
}

int main(int argc, char** argv) {
  int nOnia = (argc > 1) ? atoi(argv[1]) : 2000000;
  int nZ = (argc > 2) ? atoi(argv[2]) : 200000;
  const char* out = (argc > 3) ? argv[3] : "/tmp/zprior_v2.csv";
  long cap = (argc > 4) ? atol(argv[4]) : 300000;   // per-resonance cap
  int seed = (argc > 5) ? atoi(argv[5]) : 0;        // optional RNG seed; 0 keeps the Pythia default

  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,m,pt,y,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,pstar_pre,pstar_post1,pstar_post2,e_gamma,n_gamma\n");
  long nOut[5] = {0, 0, 0, 0, 0};

  // ---------------- quarkonia: dedicated 3S1 production ----------------
  {
    Pythia pythia;
    pythia.readString("Print:quiet = on");
    pythia.readString("Next:numberShowEvent = 0");
    pythia.readString("Onia:all(3S1) = on");
    pythia.readString("HadronLevel:QED = on");
    if (seed > 0) {
      pythia.readString("Random:setSeed = on");
      pythia.readString("Random:seed = " + std::to_string(seed));
    }
    for (int id : Q_ID) forceMuMu(pythia, id);
    if (!pythia.init()) { printf("ONIA INIT FAILED\n"); return 1; }
    for (int i = 0; i < nOnia; ++i) {
      if (!pythia.next()) continue;
      for (int s = 0; s < 4; ++s) {
        if (nOut[s] >= cap) continue;
        // The event may contain several onia. Select the first one that decays
        // to exactly two direct muons, and require exactly two final muons in
        // the event (same multiplicity condition as v2).
        int ionia = -1, pre[2] = {-1, -1};
        for (int j = 0; j < pythia.event.size(); ++j) {
          if (pythia.event[j].id() != Q_ID[s]) continue;
          int mu[2] = {-1, -1}, n = 0;
          for (int d = pythia.event[j].daughter1();
               d > 0 && d <= pythia.event[j].daughter2(); ++d) {
            if (std::abs(pythia.event[d].id()) != 13) continue;
            if (n < 2) mu[n] = d;
            ++n;
          }
          if (n == 2) { ionia = j; pre[0] = mu[0]; pre[1] = mu[1]; break; }
        }
        if (ionia < 0) continue;
        int post[2] = {-1, -1}, nmu = 0;
        for (int j = 0; j < pythia.event.size(); ++j)
          if (pythia.event[j].isFinal() && std::abs(pythia.event[j].id()) == 13) {
            if (nmu < 2) post[nmu] = j;
            ++nmu;
          }
        if (nmu != 2) continue;
        int f0 = finalMuon(pythia.event, pre[0]);
        int f1 = finalMuon(pythia.event, pre[1]);
        if (f0 < 0 || f1 < 0) continue;
        if (!((f0 == post[0] && f1 == post[1]) ||
              (f0 == post[1] && f1 == post[0]))) continue;
        const Particle& a = pythia.event[post[0]];
        const Particle& b = pythia.event[post[1]];
        Vec4 psum = a.p() + b.p();
        double m = psum.mCalc();
        if (!std::isfinite(m)) continue;
        const Vec4 frame = pythia.event[ionia].p();
        const double ps_pre = pstar(pythia.event[pre[0]].p(), frame);
        const double ps_post1 = pstar(a.p(), frame);
        const double ps_post2 = pstar(b.p(), frame);
        double egamma = 0.0; int ngamma = 0;
        sumGamma(pythia.event, pre[0], frame, egamma, ngamma);
        sumGamma(pythia.event, pre[1], frame, egamma, ngamma);
        fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d,%.9f,%.9f,%.9f,%.9f,%d\n",
                Q_NAME[s], m, psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
                (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
                (b.id() > 0 ? 1 : -1), ps_pre, ps_post1, ps_post2, egamma, ngamma);
        ++nOut[s];
      }
    }
  }

  // ---------------- Z -> mu+ mu- ----------------
  {
    Pythia pythia;
    pythia.readString("Print:quiet = on");
    pythia.readString("Next:numberShowEvent = 0");
    if (seed > 0) pythia.readString("Random:seed = " + std::to_string(seed));
    pythia.readString("WeakSingleBoson:ffbar2gmZ = on");
    forceMuMu(pythia, 23);
    pythia.readString("PhaseSpace:mHatMin = 60.");
    pythia.readString("PhaseSpace:mHatMax = 120.");
    if (!pythia.init()) { printf("Z INIT FAILED\n"); return 1; }
    for (int i = 0; i < nZ; ++i) {
      if (!pythia.next()) continue;
      Vec4 psum; int idx[2] = {-1, -1}, nmu = 0;
      for (int j = 0; j < pythia.event.size(); ++j) {
        const Particle& p = pythia.event[j];
        if (!p.isFinal() || std::abs(p.id()) != 13) continue;
        if (nmu < 2) idx[nmu] = j;
        psum += p.p(); ++nmu;
      }
      if (nmu != 2) continue;
      const Particle& a = pythia.event[idx[0]];
      const Particle& b = pythia.event[idx[1]];
      fprintf(f, "z,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d,,,,,0\n",
              psum.mCalc(), psum.pT(), psum.rap(), a.pT(), a.eta(), a.phi(),
              (a.id() > 0 ? 1 : -1), b.pT(), b.eta(), b.phi(),
              (b.id() > 0 ? 1 : -1));
      ++nOut[4];
    }
  }

  fclose(f);
  printf("priors written to %s\n", out);
  for (int s = 0; s < 4; ++s)
    printf("  %-7s %8ld pairs  (%.4f / onia event)\n", Q_NAME[s], nOut[s],
           double(nOut[s]) / std::max(nOnia, 1));
  printf("  %-7s %8ld pairs\n", "z", nOut[4]);
  return 0;
}