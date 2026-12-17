import pymupdf
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
print("pages:", doc.page_count)
bad = []
for i,p in enumerate(doc):
    t = p.get_text()
    if "??" in t: bad.append(i+1)
print("pages containing '??':", bad or "none")
for i,p in enumerate(doc):
    if p.get_images(full=True):
        pix = p.get_pixmap(dpi=90); pix.save(f"C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/work_scratch/pdfcheck/q{i+1}.png")
        print("figure on page", i+1, "images", len(p.get_images(full=True)))
doc.close()
