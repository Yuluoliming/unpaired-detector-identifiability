import os
for p in ['paper','C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets','docs']:
 print(p, os.path.isdir(p), len(os.listdir(p)) if os.path.isdir(p) else '')
print(os.listdir('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets') if os.path.isdir('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/snippets') else '')
