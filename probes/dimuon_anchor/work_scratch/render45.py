import pymupdf
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
for i in (3,4):
    pix = doc[i].get_pixmap(dpi=95); pix.save(f"C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/work_scratch/pdfcheck/p{i+1}.png")
    print("rendered p", i+1)
doc.close()
