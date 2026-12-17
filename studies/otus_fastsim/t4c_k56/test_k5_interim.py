# -*- coding: utf-8 -*-
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K
import t4c_k6_run as R
import t4c_k5_run as K5
fake = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "fake_interim")
K.BIAS_DIR = fake
R.K.BIAS_DIR = fake
before = os.path.getmtime(K.K5_JSON) if os.path.isfile(K.K5_JSON) else None
K5.main(["--variant", "interim", "--states", "jpsi"])
after = os.path.getmtime(K.K5_JSON) if os.path.isfile(K.K5_JSON) else None
print("VERIFY_JSON_UNCHANGED", before == after)
print("INTERIM_JSON_EXISTS", os.path.isfile(os.path.join(K.WORK, "K5_interim.json")))
