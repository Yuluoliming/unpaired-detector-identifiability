import glob,os,json
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*/hist_validation.json"):
    print(f,os.path.getsize(f))
