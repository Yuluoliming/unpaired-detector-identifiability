// FSR "particle gun": inject one onium at fixed pT and y, let Pythia
// decay it with HadronLevel:QED on, and record the same x definition as
// zprior_v3_qed.cc.  Used to test whether the x distribution depends on the
// pair pT when production and acceptance are removed.
//
// Build (WSL):
//   g++ -O2 -std=c++11 fsr_gun.cc -o fsr_gun $(~/hep/pythia8/bin/pythia8-config --cxxflags --libs)
// Run:
//   ./fsr_gun 200000 /tmp/fsr_gun.csv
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

static int finalMuon(const Event& ev, int idx) {
  if (ev[idx].isFinal() && std::abs(ev[idx].id()) == 13) return idx;
  for (int d = ev[idx].daughter1(); d > 0 && d <= ev[idx].daughter2(); ++d) {
    int r = finalMuon(ev, d);
    if (r >= 0) return r;
  }
  return -1;
}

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
  int nPer = (argc > 1) ? atoi(argv[1]) : 200000;
  const char* out = (argc > 2) ? argv[2] : "/tmp/fsr_gun.csv";
  const double pts[3] = {2.0, 10.0, 30.0};
  FILE* f = fopen(out, "w");
  if (!f) { printf("cannot open %s\n", out); return 1; }
  fprintf(f, "source,pt_in,pt,y,m,pt1,eta1,phi1,q1,pt2,eta2,phi2,q2,"
             "pstar_pre1,pstar_post1,x1,pstar_pre2,pstar_post2,x2,e_gamma,n_gamma\n");

  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Next:numberShowEvent = 0");
  pythia.readString("ProcessLevel:all = off");
  pythia.readString("HadronLevel:QED = on");
  for (int id : Q_ID) forceMuMu(pythia, id);
  if (!pythia.init()) { printf("INIT FAILED\n"); return 1; }

  for (int iq = 0; iq < 4; ++iq) {
    int id = Q_ID[iq];
    double m = pythia.particleData.m0(id);
    for (int ip = 0; ip < 3; ++ip) {
      double pt = pts[ip];
      double phi = 0.7;
      double y = 0.0;
      double px = pt * std::cos(phi);
      double py = pt * std::sin(phi);
      double pz = pt * std::sinh(y);
      double e = std::sqrt(m*m + pt*pt * std::cosh(y)*std::cosh(y));
      int kept = 0;
      for (int i = 0; i < nPer; ++i) {
        pythia.event.reset();
        int ionia = pythia.event.append(id, 91, 0, 0, px, py, pz, e, m);
        if (!pythia.moreDecays(ionia)) continue;
        int pre[2] = {-1, -1}, nmu = 0;
        for (int j = 0; j < pythia.event.size(); ++j) {
          if (pythia.event[j].id() == id) {
            for (int d = pythia.event[j].daughter1();
                 d > 0 && d <= pythia.event[j].daughter2(); ++d) {
              if (std::abs(pythia.event[d].id()) == 13) {
                if (nmu < 2) pre[nmu] = d;
                ++nmu;
              }
            }
          }
        }
        if (nmu != 2) continue;
        int f0 = finalMuon(pythia.event, pre[0]);
        int f1 = finalMuon(pythia.event, pre[1]);
        if (f0 < 0 || f1 < 0) continue;
        const Particle& a = pythia.event[f0];
        const Particle& b = pythia.event[f1];
        Vec4 psum = a.p() + b.p();
        double mm = psum.mCalc();
        if (!std::isfinite(mm)) continue;
        const Vec4 frame = pythia.event[ionia].p();
        double ps_pre1 = pstar(pythia.event[pre[0]].p(), frame);
        double ps_pre2 = pstar(pythia.event[pre[1]].p(), frame);
        double ps_post1 = pstar(a.p(), frame);
        double ps_post2 = pstar(b.p(), frame);
        if (ps_pre1 <= 0.0 || ps_pre2 <= 0.0) continue;
        double egamma = 0.0; int ngamma = 0;
        sumGamma(pythia.event, pre[0], frame, egamma, ngamma);
        sumGamma(pythia.event, pre[1], frame, egamma, ngamma);
        fprintf(f, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%.6f,%.6f,%.6f,%d,"
                   "%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%d\n",
                Q_NAME[iq], pt, psum.pT(), psum.rap(), mm,
                a.pT(), a.eta(), a.phi(), (a.id() > 0 ? 1 : -1),
                b.pT(), b.eta(), b.phi(), (b.id() > 0 ? 1 : -1),
                ps_pre1, ps_post1, ps_post1/ps_pre1,
                ps_pre2, ps_post2, ps_post2/ps_pre2, egamma, ngamma);
        ++kept;
      }
      printf("%s pT=%.1f kept=%d\n", Q_NAME[iq], pt, kept);
    }
  }
  fclose(f);
  printf("wrote %s\n", out);
  return 0;
}
