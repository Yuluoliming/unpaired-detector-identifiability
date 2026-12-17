import collections, statistics, time, os
p = "D:/otus_program_data/otus_fastsim/priors/biased_v1/timings.txt"
rows = [l.split() for l in open(p) if len(l.split()) == 8]
by = collections.defaultdict(list)
for r in rows:
    st, sub, ch, seed, nev, t0, t1, rc = r
    by[(st, sub)].append(float(t1) - float(t0))
launch = float(open("D:/otus_program_data/otus_fastsim/priors/biased_v1/launch_epoch.txt").read().strip())
el = time.time() - launch
print("elapsed_s %.0f  n_batches %d" % (el, len(rows)))
for k, v in sorted(by.items()):
    print(k, "n=%d wall mean %.0f min %.0f max %.0f  events/s=%.2f" % (
        len(v), statistics.mean(v), min(v), max(v), 6000 / statistics.mean(v)))
ev = sum(int(r[4]) for r in rows)
print("completed events %d -> %.1f ev/s aggregate (lower bound)" % (ev, ev / el))
