import io,glob,sys
sys.stdout.reconfigure(encoding="utf-8")
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec71.md","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec72.md","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec73.md","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec74.md","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec75.md"]:
    t=io.open(f,encoding="utf-8").read()
    print(f, len(t), "|", t.split("\n")[0][:70])
