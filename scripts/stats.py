import json, collections, os
root = os.path.join(os.environ["SCRATCH"], "Endo_edge")
c = collections.defaultdict(collections.Counter)
lm = collections.defaultdict(collections.Counter)
for s in ("train", "val", "test"):
    for line in open(f"{root}/jsonl/{s}.jsonl"):
        r = json.loads(line)
        t = json.loads(r["messages"][1]["content"])
        kind = "landmark" if t["landmark"] else ("finding" if t["abnormality_type"] else "normal_or_unknown")
        c[r["source"]][kind] += 1
        if t["landmark"]:
            lm[t["landmark"]][r["source"]] += 1
print(f"{'source':<15}{'landmark':>10}{'finding':>10}{'other':>10}")
for k in ("gastrovision", "hyperkvasir", "limuc"):
    v = c[k]
    print(f"{k:<15}{v['landmark']:>10}{v['finding']:>10}{v['normal_or_unknown']:>10}")
print()
print(f"{'landmark':<30}{'GV':>7}{'HK':>7}{'total':>8}")
tot = 0
for k, v in sorted(lm.items(), key=lambda x: -sum(x[1].values())):
    t = sum(v.values()); tot += t
    print(f"{k:<30}{v.get('gastrovision',0):>7}{v.get('hyperkvasir',0):>7}{t:>8}")
print(f"{'TOTAL':<30}{'':>7}{'':>7}{tot:>8}")
