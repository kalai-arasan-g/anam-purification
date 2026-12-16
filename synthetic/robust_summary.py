"""Summarise all synthetic scenarios (faithfulness, stability, monotonicity) into metrics_robust.json.
Run from synthetic/outputs after run_pilot.py has produced results_<scenario>.npz for every scenario."""
import json
from analyze import summarise

out = {}
for sc in ["indep", "corr", "corr03", "corr09", "hinoise"]:
    r, _ = summarise(sc)
    out[sc] = r
    m = r["main"]; inp = ["X3", "X4", "X5", "X6", "X7", "X8"]
    print(f"{sc:8s} F fitted {min(m[v]['raw']['F_mean'] for v in inp):.2f}..{max(m[v]['raw']['F_mean'] for v in inp):.2f}  "
          f"F purified {min(m[v]['purified']['F_mean'] for v in inp):.2f}..{max(m[v]['purified']['F_mean'] for v in inp):.2f}  "
          f"reversed {sum(m[v]['raw']['neg_corr_seeds'] for v in inp)}/60 -> {sum(m[v]['purified']['neg_corr_seeds'] for v in inp)}/60")
json.dump(out, open("metrics_robust.json", "w"))
