import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/pythia/lhe_to_prior.cc")
s = p.read_text(encoding="utf-8")
old = '''  if (!pythia.init()) { printf("INIT FAILED (check the LHE path)\\n"); return 2; }'''
new = '''  // Optional 4th argument: "noqed" switches OFF lepton QED radiation in the
  // timelike shower (TimeShower:QEDshowerByL, on by default). The difference
  // between the two runs is exactly the final-state-radiation effect on the
  // reconstructed dimuon mass.
  if (argc > 4 && std::string(argv[4]) == "noqed") {
    pythia.readString("TimeShower:QEDshowerByL = off");
    printf("QED radiation from leptons: OFF\\n");
  } else {
    printf("QED radiation from leptons: ON (Pythia default)\\n");
  }
  if (!pythia.init()) { printf("INIT FAILED (check the LHE path)\\n"); return 2; }'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("added the noqed switch")
