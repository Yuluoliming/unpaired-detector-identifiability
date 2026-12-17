
import re, os, hashlib
log=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.log',encoding='utf-8',errors='replace').read()
m=re.search(r'Output written on main\.pdf \((\d+) pages?, (\d+) bytes\)',log)
print('OUTPUT',m.group(0) if m else 'none')
print('PAGES',m.group(1) if m else None)
print('UNDEF_REF',len(re.findall(r'LaTeX Warning: Reference .*? undefined',log)))
print('UNDEF_CITE',len(re.findall(r'Citation .*? undefined',log)))
ov=[float(x) for x in re.findall(r'Overfull \\hbox \(([0-9.]+)pt too wide',log)]
print('OVERFULL',len(ov),'OVERFULL10',sum(1 for x in ov if x>10),'MAX',max(ov) if ov else None)
print('UNDERFULL',len(re.findall(r'Underfull \\hbox',log)))
print('PDF_SIZE',os.path.getsize('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf'))
print('PDF_SHA',hashlib.sha256(open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf','rb').read()).hexdigest())
