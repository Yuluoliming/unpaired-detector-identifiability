from PIL import Image
import os
p = os.path.join("docs","figures","progress_2026-11-07","7_02_background_vs_width_bias.png")
im = Image.open(p)
im.crop((1030, 500, 1260, 700)).resize((230*4, 200*4), Image.LANCZOS).save("C:\\Users\\AhrixMarin\\Desktop\\otus_program\\probes\\otus_fastsim\\tmp_scratch\\_c702u.png")
print("ok")
