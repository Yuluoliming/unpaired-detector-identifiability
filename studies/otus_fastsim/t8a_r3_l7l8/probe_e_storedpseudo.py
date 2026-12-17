import sys, importlib.util, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]
spec=importlib.util.spec_from_file_location("l8", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_r3_l8_fsroff_world.py")
l8=importlib.util.module_from_spec(spec); spec.loader.exec_module(l8)
model=l8.load_b0()
kern=l8.FsrKernel.load(str(l8.KERNEL_PATH), state="jpsi", variant="nominal")
sigma=l8.sigma_table(str(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r\V2_alpha_n.json"), "jpsi")
z=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\conia_pseudo_jpsi.npz")
pseudo={k:z[k] for k in z.files}
t0=__import__("time").time()
fin,diag=l8.run_e(pseudo,"jpsi",sigma,kern,model)
print("stored-pseudo E:",fin["global_bin"].size,float(fin["weight"].sum()),"diag",diag,"wall",round(__import__("time").time()-t0,1))
print("reference:",680278,2272.1956328375554)
