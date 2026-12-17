// List the Pythia settings whose names mention quarkonium production, so the
// correct keys can be used instead of guessing (Charmonium:/Bottomonium: keys
// from the 8.2 era do not exist in 8.318 and make init() fail).
#include "Pythia8/Pythia.h"
#include <cstdio>
#include <string>
using namespace Pythia8;

int main() {
  Pythia pythia;
  for (const char* pat : {"Onia", "Charmonium", "Bottomonium", "443", "553"}) {
    printf("=== settings matching \"%s\" ===\n", pat);
    vector<string> keys = pythia.settings.getKeys();
    int n = 0;
    for (const auto& k : keys) {
      if (k.find(pat) == string::npos) continue;
      printf("   %-58s = %s\n", k.c_str(),
             pythia.settings.getValString(k.c_str()).c_str());
      if (++n > 60) { printf("   ... (truncated)\n"); break; }
    }
    if (n == 0) printf("   (none)\n");
  }
  printf("=== particle data: 443 / 100443 / 553 onMode ===\n");
  for (int id : {443, 100443, 553, 100553}) {
    printf("   id=%6d  m=%.5f  onMode(initial) shown via setting string\n", id,
           pythia.particleData.m0(id));
  }
  return 0;
}
