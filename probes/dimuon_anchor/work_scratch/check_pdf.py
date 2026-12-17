import pymupdf, pathlib
pdf = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
doc = pymupdf.open(pdf)
out = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/work_scratch/pdfcheck"); out.mkdir(parents=True, exist_ok=True)
print("pages:", doc.page_count)
imgs = 0
for i, p in enumerate(doc):
    n = len(p.get_images(full=True))
    imgs += n
    t = p.get_text()
    bad = t.count("??")
    print(f"  page {i+1}: images={n}  chars={len(t)}  '??'={bad}")
print("total raster images in pdf:", imgs)
for i in range(min(3, doc.page_count)):
    pix = doc[i].get_pixmap(dpi=95)
    f = out / f"p{i+1}.png"; pix.save(f); print("  rendered", f)
doc.close()
