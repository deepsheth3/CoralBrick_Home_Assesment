"""Seeded session order for Workload A. AIPerf raw-payload directory mode loads files in sorted filename order,
so numbered symlinks fix the order identically for both engines.
Usage: make_order.py <manifest.tsv> <sessions_dir> <ordered_dir> <order.tsv> [seed]"""
import csv, os, random, sys
man, sdir, odir, out = sys.argv[1:5]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 20261221
rows = [r for r in csv.DictReader(open(man), delimiter="\t") if r["kept"] == "1"]
random.Random(seed).shuffle(rows)
os.makedirs(odir, exist_ok=True)
with open(out, "w") as f:
    f.write("position\ttrajectory_id\tsubset\tturns\n")
    for i, r in enumerate(rows):
        tid = r["trajectory_id"]
        os.symlink(f"{sdir}/{tid}.jsonl", f"{odir}/{i:04d}_{tid}.jsonl")
        f.write(f"{i}\t{tid}\t{r['subset']}\t{r['turns']}\n")
print(f"{len(rows)} sessions ordered with seed {seed}")
