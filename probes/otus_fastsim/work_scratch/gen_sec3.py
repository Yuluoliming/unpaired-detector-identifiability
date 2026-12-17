import io, sys, importlib.util, os
spec = importlib.util.spec_from_file_location('k4rep', r'C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k4_report.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
buf = io.StringIO()
old = sys.stdout
sys.stdout = buf
try:
    mod.main('')
finally:
    sys.stdout = old
open(r'C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/t4c_report_drafts/report_sec3.md','w',encoding='utf-8',newline='\n').write(buf.getvalue())
print('wrote', len(buf.getvalue()))