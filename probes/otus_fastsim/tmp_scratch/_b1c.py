import sys,os,json
sys.path.insert(0,os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A, lit_api
for doi,tag in [("10.1073/pnas.1611835114","k5doi"),("10.1371/journal.pcbi.0030189","k7doi"),("10.1093/bioinformatics/btp358","k8doi")]:
    b,cached=lit_api.fetch("https://api.crossref.org/works/"+doi,"crossref","cr_"+tag+".json")
    m=json.loads(b)["message"]
    print(tag, "|", (m.get("title") or [""])[0][:80], "|", (m.get("container-title") or [""])[:1], "|", m.get("issued",{}).get("date-parts"), "|", m.get("DOI"), "| cached",cached)
