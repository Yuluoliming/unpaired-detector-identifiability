# -*- coding: utf-8 -*-
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K
import t4c_k6_run as R
fake = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "fake_lowstat")
K.BIAS_DIR = fake
R.K.BIAS_DIR = fake
K.K6_JSON = os.path.join(K.WORK, "test_final_K6.json")
K.FIG_DIR = os.path.join(K.WORK, "test_final_figs")
existed = os.path.isfile(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K6_fsr_impact_per_cell.json"))
R.main(["--mode", "k6", "--states", "jpsi", "--variant", "final", "--bootstrap", "0"])
print("TEST_JSON", os.path.isfile(K.K6_JSON), "FIG", os.path.isfile(os.path.join(K.FIG_DIR, "K6_jpsi.png")))
print("VERIFY_JSON_CREATED", (not existed) and os.path.isfile(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K6_fsr_impact_per_cell.json")))
d = K.read_json(K.K6_JSON)
print("variant", d.get("variant"), "status", d.get("status"), "fig", d["resonances"]["jpsi"].get("figure"))
