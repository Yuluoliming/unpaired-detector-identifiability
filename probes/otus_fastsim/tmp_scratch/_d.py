import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_b5_vs_b0e_val.json'))
for x in d['differences']: print(x[0], '|', x[1], '|', x[2])
print('files:', d['sha256_a'][:16], d['sha256_b'][:16])
