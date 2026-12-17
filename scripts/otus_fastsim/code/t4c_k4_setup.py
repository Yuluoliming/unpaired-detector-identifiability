"""T4c K4 setup: write the production settings files and the run plan.

Choices come from verify/T4c/K3_pilot.json (rule documented there and in
docs/T4c_STATUS.md): J/psi pow2_ref6, psi(2S) pow2_ref6, Upsilon(1S) pow2_ref4.

The settings file of a resonance is used by BOTH FSR subsets (R4: only the FSR
switch may differ between the paired runs; FSR is a command-line flag of the
generator, so the settings text is identical).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t4c_settings import write_settings

BASE = "D:/otus_program_data/otus_fastsim/priors/biased_v1"
ALLOC = [  # state, chains per subset, seed base, batch events
    (443, 5, 20261501, 6000),
    (100443, 4, 20261601, 6000),
    (553, 3, 20261701, 6000),
]
WALL_S = 25200          # production wall clock budget: 7 h (R6 allows 10 h; leaves room for K5/K6/K8)


def main():
    k3 = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K3_pilot.json"))
    os.makedirs(BASE + "/settings", exist_ok=True)
    plan = {"task": "T4c K4 production plan", "wall_budget_s": WALL_S,
            "batch_events": 6000, "n_processes_total": 0, "resonances": {}}
    lines = []
    for state, chains, seed0, nev in ALLOC:
        blk = k3["resonances"][str(state)]
        pf = "%s/settings/set_%d_pow%d_ref%d.txt" % (BASE, state, blk["chosen_pow"], blk["chosen_ref"])
        write_settings(pf, state, blk["chosen_pow"], blk["chosen_ref"])
        ent = {"state": state, "state_name": blk["state"],
               "bias": {"pow": blk["chosen_pow"], "ref": blk["chosen_ref"],
                        "k3_chosen": blk["chosen"], "k3_rule": blk["chosen_metric"],
                        "k3_deviation": blk["deviation_applied"]},
               "settings_file": pf, "chains_per_subset": chains, "seed_base": seed0,
               "batch_events": nev, "subsets": ["nofsr", "fsr"],
               "seed_rule": "chain j uses seeds seed_base + j + m*chains_per_subset, m = 0,1,2,...;"
                            " identical for both subsets"}
        plan["resonances"][str(state)] = ent
        plan["n_processes_total"] += 2 * chains
        for subset in ("nofsr", "fsr"):
            for j in range(chains):
                lines.append("%d %s %d %d %d %d" % (state, subset, j, chains, seed0, nev))
    plan["plan_lines"] = "%s/plan.txt" % BASE
    with open(BASE + "/plan.txt", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(BASE + "/plan.json", "w") as fh:
        json.dump(plan, fh, indent=1, sort_keys=True)
    print("settings:")
    for st, e in plan["resonances"].items():
        print("  %s pow=%d ref=%d -> %s" % (st, e["bias"]["pow"], e["bias"]["ref"], e["settings_file"]))
    print("processes total:", plan["n_processes_total"], " plan lines:", len(lines))
    print(open(BASE + "/plan.txt").read())


if __name__ == "__main__":
    main()