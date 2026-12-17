#include "Pythia8/Pythia.h"
#include <cstdio>
using namespace Pythia8;
int main(){
  Pythia p; p.readString("Print:quiet = on"); p.readString("Next:numberShowEvent = 0");
  p.readString("Onia:all(3S1) = on"); p.readString("HadronLevel:QED = on");
  for(int id: {443,100443,553,100553}){p.readString(std::to_string(id)+":onMode = off");p.readString(std::to_string(id)+":onIfAny = 13");}
  if(!p.init()) return 1;
  int shown=0;
  for(int i=0;i<2000 && shown<3;i++){ if(!p.next()) continue;
    int ion=-1; for(int j=0;j<p.event.size();j++) if(p.event[j].id()==443){ion=j;break;}
    if(ion<0) continue;
    printf("event %d size %d onia mass %.6f\n",i,p.event.size(),p.event[ion].m());
    int imu[2]={-1,-1}, nmu=0;
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j];
      if(std::abs(q.id())==13 && q.isFinal()){ printf(" mu %3d id=%4d st=%2d m1=%3d m2=%3d E=%9.4f m=%.6f\n",j,q.id(),q.status(),q.mother1(),q.mother2(),q.e(),q.m()); if(nmu<2) imu[nmu]=j; nmu++;}
    }
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j];
      if(q.id()!=22) continue;
      for(int k=0;k<2;k++) if(q.mother1()==imu[k]||q.mother2()==imu[k])
        printf(" gamma %3d st=%2d m1=%3d m2=%3d E=%9.6f\n",j,q.status(),q.mother1(),q.mother2(),q.e());
    }
    shown++;
  }
  return 0;
}