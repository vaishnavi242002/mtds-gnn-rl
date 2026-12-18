"""Decoding ablation (paper Table 6, right): mean ratio to greedy, time and forward passes per variant."""
import csv, os, statistics as st, collections
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rows = list(csv.DictReader(open(os.path.join(RES, "large_seed0", "ablation_decoding.csv"))))
by = collections.defaultdict(list)
for r in rows:
    by[r["variant"]].append(r)
print(f"{len({(r['family'], r['n'], r['seed']) for r in rows})} graphs")
for v, R in by.items():
    print(f"{v:32s} ratio {st.mean(float(r['ratio']) for r in R):.3f}  time {st.mean(float(r['seconds']) for r in R):.2f}s"
          f"  passes {st.mean(float(r['forward_passes']) for r in R):.1f}")
