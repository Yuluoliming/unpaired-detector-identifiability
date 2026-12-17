import pymupdf
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
probes = ["fsr_isolation", "boost_roundtrip", "rebuild_verification_4vec",
          "split_difference", "band_stability", "hist_validation"]
for q in probes:
    pages = [p.number+1 for p in doc if p.search_for(q)]
    print(f"  {'FOUND  ' if pages else 'missing'} {q:30s} {pages[:3]}")
doc.close()
