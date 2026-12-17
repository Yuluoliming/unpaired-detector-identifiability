# -*- coding: utf-8 -*-
import csv,os,collections
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv",encoding="utf-8-sig")))
print(rows[0].keys()); print("n",len(rows))
for col in ["类别","所属主题","相关度","是否公开代码","对象"]:
    print("\n",col,collections.Counter(r[col] for r in rows).most_common(12))
print("\nhead")
for r in rows[:3]: print({k:r[k] for k in r})
