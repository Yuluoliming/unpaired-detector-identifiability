#include "Pythia8/Pythia.h"
#include <cstdio>
using namespace Pythia8;
int main(){
  Pythia p; p.readString("Print:quiet = on"); p.readString("Next:numberShowEvent = 0");
  p.readString("Onia:all(3S1) = on"); p.readString("HadronLevel:QED = on");
  for(int id: {443,100443,553,100553}){p.readString(std::to_string(id)+":onMode = off");p.readString(std::to_string(id)+":onIfAny = 13");}
  if(!p.init()) return 1;
  for(int i=0;i<500;i++){ if(!p.next()) continue;
    bool has=false; for(int j=0;j<p.event.size();j++) if(p.event[j].id()==443){has=true;break;}
    if(!has) continue;
    printf("event %d size %d\n",i,p.event.size());
    for(int j=0;j<p.event.size();j++){const Particle& q=p.event[j];
      if(q.id()==22 || std::abs(q.id())==13 || q.id()==443)
        printf("%3d id=%5d st=%2d m1=%3d m2=%3d E=%9.3f pT=%8.3f eta=%7.3f\n",j,q.id(),q.status(),q.mother1(),q.mother2(),q.e(),q.pT(),q.eta());
    }
    break;
  }
  return 0;
}