import hashlib,os,json
b=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex','rb').read()
print(len(b),hashlib.sha256(b).hexdigest())
print(json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))['counts'])
