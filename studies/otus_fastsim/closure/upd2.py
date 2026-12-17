import io
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_STATUS.md'
s=io.open(p,encoding='utf-8').read()
s=s.replace('工作树仅 T7b 未跟踪 artifacts/ksim/N1–N6。','工作树仅 T7b 未跟踪的 artifacts/ksim/N1…（运行中陆续生成）。')
s=s.replace('工作树只剩 T7b 未跟踪 artifacts/ksim/N1–N6。','工作树只剩 T7b 未跟踪的 artifacts/ksim/N1…（运行中陆续生成）。')
io.open(p,'w',encoding='utf-8').write(s)
print('ok')