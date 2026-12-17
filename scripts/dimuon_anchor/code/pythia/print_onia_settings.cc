// Print the actual Pythia 8.3 quarkonium settings via the supported API
// settings.list(match). Earlier guesses at per-process "Charmonium:..." flags
// belong to the 8.2 era and make init() fail in 8.318.
#include "Pythia8/Pythia.h"
#include <cstdio>
using namespace Pythia8;

int main() {
  Pythia pythia;
  printf("\n########## Onia ##########\n");
  pythia.settings.list("Onia");
  printf("\n########## 443 ##########\n");
  pythia.settings.list("443");
  printf("\n########## 553 ##########\n");
  pythia.settings.list("553");
  printf("\n########## HardQCD ##########\n");
  pythia.settings.list("HardQCD:gg2ccbar");
  printf("\n########## Resonance ##########\n");
  pythia.settings.list("Resonance:hardProcess");
  return 0;
}
