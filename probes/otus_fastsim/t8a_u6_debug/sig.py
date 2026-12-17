import importlib.util, sys, time, inspect
sys.path.insert(0, r'C:\Users\AhrixMarin\Desktop\otus_program\src')
spec = importlib.util.spec_from_file_location('c', r'C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_u6_compare.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print(inspect.signature(m.fit_one))
print(inspect.signature(m.hist_for))
print(inspect.signature(m.main) if hasattr(m,'main') else 'no main')
