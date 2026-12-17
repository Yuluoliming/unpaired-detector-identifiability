# -*- coding: utf-8 -*-
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K
import t4c_k6_run as R
fake = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "fake_interim")
K.BIAS_DIR = fake
R.K.BIAS_DIR = fake
K.set_bias_suffix("_interim")
before = os.path.getmtime(K.K6_JSON) if os.path.isfile(K.K6_JSON) else None
R.main(["--mode", "k6", "--states", "jpsi", "--variant", "interim", "--bootstrap", "0"])
after = os.path.getmtime(K.K6_JSON) if os.path.isfile(K.K6_JSON) else None
print("VERIFY_JSON_UNCHANGED", before == after)
print("INTERIM_JSON_EXISTS", os.path.isfile(os.path.join(K.WORK, "K6_interim.json")))
print("INTERIM_FIG_EXISTS", os.path.isfile(os.path.join(K.WORK, "figs_interim", "K6_jpsi.png")))
