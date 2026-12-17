// T4b G1: probe spinType of the 3S1 onia states (MEtype 102 requires spinType 3).
#include "Pythia8/Pythia.h"
#include <cstdio>
using namespace Pythia8;
int main() {
  Pythia pythia;
  pythia.readString("Print:quiet = on");
  pythia.readString("Onia:all(3S1) = on");
  if (!pythia.init()) return 1;
  for (int id : {443, 100443, 553, 100553}) {
    printf("id=%d spinType=%d m0=%.6f mWidth=%.6g\n", id,
           pythia.particleData.spinType(id),
           pythia.particleData.m0(id), pythia.particleData.mWidth(id));
  }
  return 0;
}
