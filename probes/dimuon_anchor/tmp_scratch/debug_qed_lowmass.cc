#include "Pythia8/Pythia.h"
#include <cstdio>
using namespace Pythia8;
int main(){
  Pythia p; p.readString("Print:quiet = on"); p.readString("Next:numberShowEvent = 0");
  p.readString("Onia:all(3S1) = on"); p.readString("HadronLevel:QED = on");
  for(int id: {443,100443,553,100553}){p.readString(std::to_string(id)+":onMode = off");p.readString(std::to_string(id)+":onIfAny = 13");}
  if(!p.init()) return 1;
  int shown=0;
  for(int i=0;i<5000 && shown<2;i++){ if(!p.next()) continue;
    int ion=-1; for(int j=0;j<p.event.size();j++) if(p.event[j].id()==443){ion=j;break;}
    if(ion<0) continue;
    int imu[2]={-1,-1}, nmu=0; double m2=0;
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j]; if(std::abs(q.id())==13 && q.isFinal()){if(nmu<2) imu[nmu]=j; nmu++;}}
    if(nmu!=2) continue;
    Vec4 ps=p.event[imu[0]].p()+p.event[imu[1]].p(); double m=ps.mCalc();
    if(m>3.0) continue;
    printf("event %d size %d onia_index %d onia_m %.6f pair_m %.6f\n",i,p.event.size(),ion,p.event[ion].m(),m);
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j];
      if(q.id()==22) printf(" gamma %3d st=%2d m1=%3d m2=%3d E=%9.6f pT=%8.4f\n",j,q.status(),q.mother1(),q.mother2(),q.e(),q.pT());
    }
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j];
      if(q.mother1()==ion||q.mother2()==ion) printf(" daughter %3d id=%4d st=%2d E=%9.5f\n",j,q.id(),q.status(),q.e());
    }
    shown++;
  }
  return 0;
}