
import hashlib
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_fitted_point.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_by_cell_set.json","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_fitted_point.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_by_cell_set.py"]:
 h=hashlib.sha256(open(p,"rb").read()).hexdigest()
 print(p,h)
