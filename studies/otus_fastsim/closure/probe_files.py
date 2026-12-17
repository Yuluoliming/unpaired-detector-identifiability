import glob,os,sys
sys.stdout.reconfigure(encoding="utf-8")
for pat in ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/*.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/*.npz","D:/otus_program_data/otus_fastsim/anchors/*","D:/otus_program_data/otus_fastsim/priors/fsr_v2/*"):
    print("###",pat)
    for f in sorted(glob.glob(pat)):
        if os.path.isfile(f):
            print("%-44s %12d" % (os.path.basename(f), os.path.getsize(f)))
