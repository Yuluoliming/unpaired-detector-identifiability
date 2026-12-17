import pymupdf, re
doc = pymupdf.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
plain = re.sub(r"\s+", " ", "".join(p.get_text() for p in doc))
print("pages:", doc.page_count)
print("  Z panel caption:", "fourth panel without a ratio strip" in plain)
print("  S/B 0.03 stated :", "0.03" in plain)
print("  no 'absent' claim:", "absent from the mass-response" not in plain)
print("  unresolved refs :", "??" in plain)
for i,p in enumerate(doc):
    imgs = p.get_images(full=True)
    if imgs:
        t = p.get_text()
        if "fourth panel" in t or "Mass response of the fast simulator" in t:
            pix = p.get_pixmap(dpi=100); pix.save(f"C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/work_scratch/pdfcheck/zfig_p{i+1}.png")
            print(f"  fig4 on page {i+1} -> work/pdfcheck/zfig_p{i+1}.png")
doc.close()
