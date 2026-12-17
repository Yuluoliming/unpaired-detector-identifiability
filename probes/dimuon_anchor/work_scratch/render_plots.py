import pymupdf, pathlib
src = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\PaperPlots")
out = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\work\paperplots")
for name in ("ppttbarPaperPlots.pdf", "ppzeePaperPlots.pdf"):
    doc = pymupdf.open(src / name)
    print(f"=== {name}: {doc.page_count} pages")
    for i in range(min(3, doc.page_count)):
        p = doc[i]
        pix = p.get_pixmap(dpi=110)
        f = out / f"{name[:-4]}_p{i}.png"
        pix.save(f)
        print("   saved", f.name, f"{pix.width}x{pix.height}")
        txt = p.get_text().strip().replace("\n", " | ")
        print("   text:", txt[:400])
    doc.close()
