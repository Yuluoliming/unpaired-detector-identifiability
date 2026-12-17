import pymupdf, pathlib
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
print("pages:", doc.page_count)
tot = 0
for i,p in enumerate(doc):
    n=len(p.get_images(full=True)); tot+=n
    t=p.get_text()
    print(f"  p{i+1}: images={n} refs_undefined={'??' in t}")
print("total images:", tot)
pix = doc[1].get_pixmap(dpi=95); pix.save("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/work_scratch/pdfcheck/p2_goals.png")
pix = doc[2].get_pixmap(dpi=95); pix.save("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/work_scratch/pdfcheck/p3_extrap.png")
doc.close()
print("rendered p2,p3")
