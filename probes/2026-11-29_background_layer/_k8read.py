import json, os
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bg_joint_K8.json")))
for res in ("Z","J"):
    for m in ("B","A"):
        v = d[res][m]
        print("%s %s | mean_a %.4e mean_s %.4f | pull_a %+.2f w %.3f | pull_s %+.2f w %.3f | chi2/ndf %.3f | sd_s %.3e sig_s %.4e"
              % (res, m, v["mean_a"], v["mean_s"], v["pull_a_mean"], v["pull_a_width"],
                 v["pull_s_mean"], v["pull_s_width"], v["chi2_over_ndf"], v["sd_s"], v["sig_s"]))
