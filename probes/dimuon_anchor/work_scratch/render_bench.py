import pymupdf
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
for p in doc:
    if "Benchmark against simpler" in p.get_text():
        pix = p.get_pixmap(dpi=150)
        pix.save("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/bench_page.png")
        print("rendered page", p.number+1, "->", "C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/bench_page.png")
        break
doc.close()
