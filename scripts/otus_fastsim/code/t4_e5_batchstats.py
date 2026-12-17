"""T4 / E5: per-batch statistics from the Pythia batch logs.

Each batch prints one line at the end:  BATCH <tag> <seed> <events> <has553> <accepted>
This parser collects them into work/priors/ups1s_v1_batches.json together with the CSV
row count of each batch (cross-check against <accepted>).

Usage: py -3.10 code/t4_e5_batchstats.py [--log-dir DIR] [--csv-dir DIR] [--out PATH]
"""
import argparse, glob, json, os, re

PAT = re.compile(r"^BATCH\s+(\S+)\s+seed=(\d+)\s+events=(\d+)\s+has553=(\d+)\s+accepted=(\d+)\s*$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=os.path.join("work", "priors", "logs"))
    ap.add_argument("--csv-dir", default=os.path.join("work", "priors", "raw"))
    ap.add_argument("--out", default=os.path.join("work", "priors", "ups1s_v1_batches.json"))
    a = ap.parse_args()

    batches, missing = [], []
    logs = [p for p in glob.glob(os.path.join(a.log_dir, "log_*.txt"))
            if re.fullmatch(r"log_\d+\.txt", os.path.basename(p))]
    for log in sorted(logs, key=lambda p: int(re.search(r"log_(\d+)", p).group(1))):
        idx = int(re.search(r"log_(\d+)", log).group(1))
        tag = None
        with open(log, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = PAT.match(line.strip())
                if m:
                    tag = m
        csv = os.path.join(a.csv_dir, f"batch_{idx}.csv")
        n_csv = None
        if os.path.exists(csv):
            with open(csv, "rb") as f:
                n_csv = sum(1 for _ in f) - 1
        if tag is None:
            missing.append({"batch": idx, "log": os.path.basename(log), "n_csv_rows": n_csv})
            continue
        batches.append({
            "batch": idx, "tag": tag.group(1), "seed": int(tag.group(2)),
            "events": int(tag.group(3)), "has553": int(tag.group(4)),
            "accepted": int(tag.group(5)), "n_csv_rows": n_csv,
            "accepted_rate_per_event": int(tag.group(5)) / max(int(tag.group(3)), 1),
            "has553_rate_per_event": int(tag.group(4)) / max(int(tag.group(3)), 1),
        })

    tot_ev = sum(b["events"] for b in batches)
    tot_h = sum(b["has553"] for b in batches)
    tot_acc = sum(b["accepted"] for b in batches)
    out = {
        "task": "T4 E5 Upsilon(1S) batches",
        "n_batches_logged": len(batches),
        "n_batches_missing_batch_line": len(missing),
        "totals": {"events": tot_ev, "has553": tot_h, "accepted": tot_acc,
                   "accepted_per_event": (tot_acc / tot_ev) if tot_ev else None,
                   "has553_per_event": (tot_h / tot_ev) if tot_ev else None},
        "batches": batches,
        "missing": missing,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"batches with BATCH line: {len(batches)}   missing: {len(missing)}")
    print(f"totals: events={tot_ev:,}  has553={tot_h:,}  accepted={tot_acc:,}")
    if tot_ev:
        print(f"rates : accepted/event={tot_acc/tot_ev:.5f}  has553/event={tot_h/tot_ev:.5f}")
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
