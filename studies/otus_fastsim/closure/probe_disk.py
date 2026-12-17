import glob,os,sys
sys.stdout.reconfigure(encoding="utf-8")
def tot(pat):
    fs=[f for f in glob.glob(pat,recursive=True) if os.path.isfile(f)]
    return len(fs), sum(os.path.getsize(f) for f in fs)
for pat in ("D:/otus_program_data/otus_fastsim/priors/fsr_v2/*","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/*","D:/otus_program_data/otus_fastsim/anchors/*","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/*","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw/**/*.csv"):
    n,b=tot(pat); print("%-32s %5d files %12.2f MB" % (pat,n,b/1048576))
