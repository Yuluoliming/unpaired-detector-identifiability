# -*- coding: utf-8 -*-
import json
s = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/seeds_raw.json", encoding="utf-8"))["S4"]
print("top keys:", list(s.keys()))
print("seed:", {k: s["seed"][k] for k in s["seed"] if k != "arxiv_record"})
ar = s.get("arxiv_record") or s["seed"].get("arxiv_record")
if ar:
    print("rec keys:", list(ar.keys()))
    print("title:", ar.get("title"))
    print("cat:", ar.get("primary_category"), "| abstract chars:", len(ar.get("abstract") or ""))
else:
    print("NO arxiv record stored")
