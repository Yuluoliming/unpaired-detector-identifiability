
"""T8a U2 plan: pre-registered sample sizes, seeds, batch layout -> plan.json + jobs.tsv.

R4: this plan is written BEFORE any production event is generated; afterwards the
sizes / seeds / batch size are not changed.  R7: every seed is recorded here and in
the manifest of the merged npz.
"""
import datetime, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SET = "D:/otus_program_data/otus_fastsim/priors/fsr_v2/settings"
BIN = "/home/ahrixmarin/t8a_work/t8a_fsr_v2_gen"
WSLWS = "/mnt/c/Users/AhrixMarin/Desktop/otus_program"
BATCH = 20000


def wsl(p):
    """the WSL form of an absolute Windows path (M4 fix 7, 2026-12-08: the paths are absolute since M4; they were
    relative to the old project root and prefixed with it)"""
    p = p.replace("\\", "/")
    return "/mnt/" + p[0].lower() + p[2:]

SAMPLES = [
    # name, group, state, settings, chains, events/chain, note
    ("jpsi",        "a", "443",    "onia_443.txt",        3, 120000, "unbiased"),
    ("psi2s",       "a", "100443", "onia_100443.txt",     3, 120000, "unbiased"),
    ("ups1s",       "a", "553",    "onia_553.txt",        3, 120000, "unbiased"),
    ("jpsi_bias",   "b", "443",    "onia_443_bias.txt",   3, 900000, "biased K3 pow2_ref6"),
    ("psi2s_bias",  "b", "100443", "onia_100443_bias.txt",3, 550000, "biased K3 pow2_ref6"),
    ("ups1s_bias",  "b", "553",    "onia_553_bias.txt",   3,  60000, "biased K3 pow2_ref4"),
    ("jpsi_nompi",  "c", "443",    "onia_443_nompi.txt",  1, 160000, "PartonLevel:MPI=off"),
    ("z",           "d", "23",     "z_mumu.txt",          1, 200000, "Z/gamma* -> mumu"),
]
BASE = {"a": 20271001, "b": 20271101, "c": 20271201, "d": 20271301}
SIDX = {"443": 0, "100443": 1, "553": 2, "23": 0}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

samples, jobs = [], []
allseeds = {}
for name, grp, state, st, nch, per, _note in SAMPLES:
    nb = (per + BATCH - 1) // BATCH
    chains = []
    for c in range(nch):
        batches = []
        for b in range(nb):
            seed = BASE[grp] + 1000 * c + 100 * SIDX[state] + b
            n_ev = min(BATCH, per - b * BATCH)
            csv_p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/raw/%s/c%d/batch_%03d.csv" % (name, c, b)
            log_p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/logs/%s_c%d_%03d.log" % (name, c, b)
            jobs.append(dict(sample=name, chain=c, batch=b, seed=seed, n_events=n_ev,
                             state=state, settings=st, csv=csv_p, log=log_p))
            batches.append(dict(batch=b, seed=seed, n_events=n_ev, csv=csv_p, log=log_p))
            key = (name, seed)
            assert key not in allseeds, "duplicate seed %d in %s" % (seed, name)
            allseeds[key] = 1
        chains.append(dict(chain=c, batches=batches))
    samples.append(dict(name=name, group=grp, state=state, physics="onia" if state != "23" else "z",
                        settings=os.path.join(SET, st), settings_sha256=sha256(os.path.join(ROOT, SET, st)),
                        qed=1, chains=len(chains), events_per_chain=per, batch_size=BATCH,
                        n_batches=nb, n_events=nb * 0 if False else sum(x["n_events"] for x in chains for x in x["batches"]),
                        chain_list=chains))

# uniqueness within each sample (cross-group reuse between different states is documented)
for s in samples:
    seeds = [b["seed"] for c in s["chain_list"] for b in c["batches"]]
    assert len(set(seeds)) == len(seeds), s["name"]

plan = dict(task="T8a U2", written_before_generation=True,
            created=datetime.datetime.now().isoformat(timespec="seconds"),
            binary=BIN, pythia="8.318", batch_size=BATCH,
            rules=dict(R4="sizes/seeds/batching fixed before generation",
                       R6="<=12 concurrent processes, per-batch .done markers, resumable",
                       R7="all seeds recorded (seed = BASE_group + 1000*chain + 100*state_index + batch)"),
            seed_bases=BASE, state_index=SIDX,
            total_events=sum(s["n_events"] for s in samples),
            total_batches=len(jobs), max_concurrency=11, samples=samples)
os.makedirs(os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2"), exist_ok=True)
with open(os.path.join(ROOT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2/plan.json"), "w") as f:
    json.dump(plan, f, indent=1)

lines = []
for j in jobs:
    out = os.path.join(ROOT, j["csv"]).replace("\\", "/")
    lines.append("mkdir -p %s && cd %s && if [ -s %s.done ]; then exit 0; fi; %s %d %d %s %s %s %s 1 > %s 2>&1 && touch %s.done"
                 % (wsl(os.path.dirname(out)), WSLWS, wsl(out),
                    BIN, j["n_events"], j["seed"], wsl(out), j["sample"], j["state"],
                    wsl(SET) + "/" + j["settings"], wsl(j["log"]),
                    wsl(out)))
with open(os.path.join(ROOT, "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u2/jobs.tsv"), "w", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print("samples", len(samples), "batches", len(jobs), "events", plan["total_events"])
for s in samples:
    print("  %-11s state=%-6s chains=%d per_chain=%d events=%d" % (s["name"], s["state"], s["chains"], s["events_per_chain"], s["n_events"]))
print("first job:", lines[0])
print("last  job:", lines[-1])
