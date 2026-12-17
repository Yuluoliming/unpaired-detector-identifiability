from PIL import Image
im = Image.open("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/7_02_background_vs_width_bias.png")
im.crop((680, 500, 1300, 700)).resize((620*3, 200*3), Image.LANCZOS).save("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/_c702v.png")
print("ok")
