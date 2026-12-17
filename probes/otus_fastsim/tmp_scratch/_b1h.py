import sys,os,json
sys.path.insert(0,os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A, lit_api
h=lit_api.inspire_query("recid:2760415 or recid:2703877 or recid:2697177", size=10, tag="t2b_b1_pmeta")
for x in h["hits"]["hits"]:
    n=lit_api.inspire_norm(x); md=x["metadata"]
    print(n["recid"], n["year"], n["journal_ref"], json.dumps(md.get("publication_info"),ensure_ascii=False)[:250])
