import os
for base in ["code","results","paper","docs","D:/otus_program_data/dimuon_anchor/hists"]:
    for cur, dirs, files in os.walk(base):
        for n in files:
            if n.lower() in ("nul","con","aux","prn") or n.startswith("~$"):
                print(repr(os.path.join(cur,n)))
