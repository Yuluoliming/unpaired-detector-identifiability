#include "Pythia8/Pythia.h"
#include <cstdio>
using namespace Pythia8;
int main(){
  Pythia p; p.readString("Print:quiet = on"); p.readString("Next:numberShowEvent = 0");
  p.readString("Onia:all(3S1) = on"); p.readString("HadronLevel:QED = on");
  for(int id: {443,100443,553,100553}){p.readString(std::to_string(id)+":onMode = off");p.readString(std::to_string(id)+":onIfAny = 13");}
  if(!p.init()) return 1;
  int shown=0;
  for(int i=0;i<5000 && shown<1;i++){ if(!p.next()) continue;
    int imu[2]={-1,-1}, nmu=0;
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j]; if(std::abs(q.id())==13 && q.isFinal()){if(nmu<2) imu[nmu]=j; nmu++;}}
    if(nmu!=2) continue;
    Vec4 ps=p.event[imu[0]].p()+p.event[imu[1]].p(); double m=ps.mCalc();
    if(m>3.0) continue;
    printf("event %d size %d pair_m %.6f\n",i,p.event.size(),m);
    for(int k=0;k<2;k++){int j=imu[k]; printf("mu %d id=%d E=%.5f m1=%d m2=%d\n",j,p.event[j].id(),p.event[j].e(),p.event[j].mother1(),p.event[j].mother2());
      int mom=p.event[j].mother1(); int depth=0;
      while(mom>0 && depth<10){printf("  ancestor %d id=%d st=%d m=%.6f E=%.5f\n",mom,p.event[mom].id(),p.event[mom].status(),p.event[mom].m(),p.event[mom].e()); mom=p.event[mom].mother1(); depth++;}
    }
    int nOnia=0; for(int j=0;j<p.event.size();j++) if(std::abs(p.event[j].id())==443){printf("onia %d st=%d m=%.6f E=%.5f daughters:",j,p.event[j].status(),p.event[j].m(),p.event[j].e()); for(int k=j+1;k<(int)p.event.size() && k<j+8;k++) if(p.event[k].mother1()==j||p.event[k].mother2()==j) printf(" %d(id%d,E%.4f)",k,p.event[k].id(),p.event[k].e()); printf("\n"); nOnia++;}
    printf("nOnia %d\n",nOnia); shown++;
  }
  return 0;
}