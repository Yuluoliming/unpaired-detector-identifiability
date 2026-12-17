import hashlib, pathlib, shutil, sys
p = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
bak = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_f10')
if bak.exists():
    print('backup already exists, abort'); sys.exit(1)
shutil.copy2(p, bak)
raw = p.read_bytes()
CRLF = chr(13) + chr(10)
def crlf(s):
    return s.replace('\n', CRLF).encode('utf-8')
pairs = []
pairs.append((crlf('''\\bibitem{paganini2018} M.~Paganini, L.~de Oliveira, B.~Nachman,\nPhys.\\ Rev.\\ Lett.\\ 120, 042003 (2018).'''), crlf('''\\bibitem{paganini2018} M.~Paganini, L.~de Oliveira, B.~Nachman,\n\\textquotedblleft{}CaloGAN: Simulating 3D High Energy Particle Showers in\nMulti-Layer Electromagnetic Calorimeters with Generative Adversarial\nNetworks\\textquotedblright{}, Phys.\\ Rev.\\ D 97, 014021 (2018),\narXiv:1712.10321.''')))
pairs.append((crlf('5(1), 13 (2021), arXiv:2005.05334 (BADGER).'), crlf('5(1), 13 (2021), arXiv:2005.05334.')))
pairs.append((crlf('''\\bibitem{seitzer2022} M.~Seitzer \\emph{et al.}, arXiv:2203.09168.'''), crlf('''\\bibitem{seitzer2022} M.~Seitzer, A.~Tavakoli, D.~Anti{\\'c}, G.~Martius,\n\\textquotedblleft{}On the Pitfalls of Heteroscedastic Uncertainty Estimation\nwith Probabilistic Neural Networks\\textquotedblright{}, ICLR 2022,\narXiv:2203.09168.''')))
pairs.append((crlf('''\\bibitem{stirn2022} A.~Stirn \\emph{et al.}, arXiv:2212.09184.'''), crlf('''\\bibitem{stirn2022} A.~Stirn, H.-H.~Wessels, M.~Schertzer, L.~Pereira,\nN.~E.~Sanjana, D.~A.~Knowles, \\textquotedblleft{}Faithful Heteroscedastic\nRegression with Neural Networks\\textquotedblright{}, AISTATS 2023,\nPMLR 206:5593--5613, arXiv:2212.09184.''')))
out = raw
for old, new in pairs:
    n = out.count(old)
    print('count', n)
    if n != 1:
        print('unexpected count, abort'); sys.exit(1)
    out = out.replace(old, new)
p.write_bytes(out)
print('bytes', len(out))
print('sha256', hashlib.sha256(out).hexdigest())
print('backup', bak.stat().st_size, hashlib.sha256(bak.read_bytes()).hexdigest())