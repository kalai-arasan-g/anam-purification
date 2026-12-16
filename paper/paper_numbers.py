"""Recompute every number quoted in the manuscript from the saved experiment outputs.

Reads synthetic/outputs and realdata/outputs; writes results/numbers.json.
Usage (from the repository root): python paper/paper_numbers.py
"""
import sys, json, glob, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "synthetic"))
from anam_pilot import purify_pair
from scipy.stats import norm

R = os.path.join(ROOT, "realdata", "outputs"); PIL = os.path.join(ROOT, "synthetic", "outputs")
N = {}

# ---------------- synthetic pilot ----------------
pm = json.load(open(f"{PIL}/metrics.json"))
N["synthetic"] = {}
for sc in ["indep", "corr"]:
    m = pm[sc]
    meta = json.load(open(f"{PIL}/meta_{sc}.json"))
    N["synthetic"][sc] = {
        "seeds": m["seeds"], "rho": m["rho"],
        "test_dev_mean": m["test_dev"]["mean"], "test_dev_sd": m["test_dev"]["sd"], "oracle_dev": m["test_dev"]["oracle"],
        "epochs": [r["epochs"] for r in meta["runs"]], "secs": [r["secs"] for r in meta["runs"]],
        "main": {v: {k: m["main"][v][k] for k in ["raw", "purified"]} for v in m["main"]},
        "pair": m["pair"], "mono_X3": m["mono_X3"]}

# ---------------- monotonicity search (truth level) ----------------
G = 50
xg = -1 + (2 * np.arange(G) + 1) / G
sig = lambda z: 1 / (1 + np.exp(-z))
CAND = {
    "-(x3+0.5)exp(-x4)": lambda a, b: -(a + .5) * np.exp(-b),
    "-2 sigmoid(8(x3-x4))": lambda a, b: -2 * sig(8 * (a - b)),
    "-4 max(x3-x4, 0)": lambda a, b: -4 * np.maximum(a - b, 0),
    "-(x3-x4)^3": lambda a, b: -(a - b) ** 3,
    "-x3 (1+x4)^2": lambda a, b: -a * (1 + b) ** 2,
    "-2 sigmoid(8(x3+x4))": lambda a, b: -2 * sig(8 * (a + b)),
}
def joint_w(rho, n=2_000_000, seed=0):
    r = np.random.default_rng(seed)
    z = r.standard_normal((n, 2)); z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    u = 2 * norm.cdf(z) - 1
    H, _, _ = np.histogram2d(u[:, 0], u[:, 1], bins=G, range=[[-1, 1], [-1, 1]])
    return (H + 1e-9) / (H + 1e-9).sum()
A, B = np.meshgrid(xg, xg, indexing="ij"); z0 = np.zeros(G)
h2 = []
for rho in [0.0, 0.6, 0.9, -0.6, -0.9]:
    W = joint_w(rho) if rho else np.outer(np.full(G, 1 / G), np.full(G, 1 / G))
    for nm, f in CAND.items():
        Hm = f(A, B)
        tot = (W * (Hm - (W * Hm).sum()) ** 2).sum()
        s3, _, _, _, o = purify_pair(Hm, W, z0, z0)
        _, _, _, _, om = purify_pair(Hm, W, z0, z0, mono_j="dec")
        up = np.diff(s3)
        h2.append({"design": nm, "rho": rho, "worst_rel": float(max(up.max(), 0) / np.ptp(s3)),
                   "n_up": int((up > 1e-9).sum()), "gap_pct": float(max(0, 100 * (om - o) / tot))})
N["h2"] = h2

# ---------------- real data ----------------
def realdata(ds, out):
    J = json.load(open(f"{R}/{out}/purified_generic.json")); S = J["seeds"]; M = J["meta"]
    seeds = sorted(S, key=int)
    runs = {}
    for s in seeds:
        jf = f"{R}/{out}/seed{s}.json"
        r = json.load(open(jf)); runs[s] = {k: r.get(k) for k in ["test_nll", "test_rmse", "test_mae", "epochs", "secs", "val_nll"]}
    pairs = list(S[seeds[0]]["pair"])
    fac = {}
    for v in M["mains"]:
        w, g = np.array(M["w"][v]), np.array(M["glm"][v])
        rms = lambda c: float(np.sqrt(np.dot(w, (np.array(c) - g) ** 2)))
        corr = lambda c: float(np.dot(w, np.array(c) * g) / np.sqrt(np.dot(w, np.array(c) ** 2) * np.dot(w, g * g) + 1e-30))
        fac[v] = {"in_pair": any(v in p.split(":") for p in pairs),
                  "gap_plotted": [rms(S[s]["main"][v]["plotted"]) for s in seeds],
                  "gap_purified": [rms(S[s]["main"][v]["purified"]) for s in seeds],
                  "corr_plotted": [corr(S[s]["main"][v]["plotted"]) for s in seeds],
                  "corr_purified": [corr(S[s]["main"][v]["purified"]) for s in seeds],
                  "glm_sd": float(np.sqrt(np.dot(w, g ** 2))),
                  "labels": M["labels"][v], "glm": M["glm"][v],
                  "plotted": {s: S[s]["main"][v]["plotted"] for s in seeds},
                  "purified": {s: S[s]["main"][v]["purified"] for s in seeds}}
    pr = {p: {"sd_raw": [S[s]["pair"][p]["sd_raw"] for s in seeds], "sd_pure": [S[s]["pair"][p]["sd_pure"] for s in seeds],
              "gap": [S[s]["pair"][p]["constrained_gap"] for s in seeds]} for p in pairs}
    mono = {s: S[s]["mono"] for s in seeds}
    return {"seeds": seeds, "runs": runs, "factors": fac, "pairs": pr, "mono": mono,
            "max_pred_change": max(S[s]["max_pred_change"] for s in seeds)}

N["bemtpl97"] = realdata("bemtpl97", "out_bemtpl97")
N["fremtpl2"] = realdata("fremtpl2", "out_fremtpl2")
N["ausprivauto"] = realdata("ausprivauto", "out_ausprivauto")
N["fremtpl2"]["selection"] = json.load(open(f"{R}/out_fremtpl2/selection.json"))
N["ausprivauto"]["selection"] = json.load(open(f"{R}/out_ausprivauto/selection.json"))
# component offsets (BatchNorm centring) for the authors' seed on beMTPL97
b2000 = json.load(open(f"{R}/out_bemtpl97/seed2000.json"))
N["bemtpl97"]["train_means_seed2000"] = b2000["train_means"]

N["ausprivauto_hp3"] = realdata("ausprivauto", "out_ausprivauto_hp3")
N["ausprivauto_hp5"] = realdata("ausprivauto", "out_ausprivauto_hp5")
N["ausprivauto_failed"] = realdata("ausprivauto", "out_ausprivauto/not_converged")
N["convergence"] = json.load(open(f"{R}/convergence.json"))
N["synthetic_robust"] = json.load(open(f"{PIL}/metrics_robust.json"))
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(N, open(os.path.join(ROOT, "results", "numbers.json"), "w"), indent=1)

# ---------------- print the headline numbers ----------------
def rng(x): return f"{min(x):.3f}..{max(x):.3f}"
for ds in ["bemtpl97", "fremtpl2", "ausprivauto", "ausprivauto_hp3", "ausprivauto_hp5", "ausprivauto_failed"]:
    D = N[ds]
    print(f"\n== {ds}: seeds {D['seeds']}  max pred change {D['max_pred_change']:.1e}")
    for s, r in D["runs"].items(): print("  run", s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    for v, f in D["factors"].items():
        print(f"  {v:11s} pair={f['in_pair']!s:5s} gap plotted med {np.median(f['gap_plotted']):.3f} [{rng(f['gap_plotted'])}] "
              f"purified med {np.median(f['gap_purified']):.3f} [{rng(f['gap_purified'])}] neg corr plotted {sum(c < 0 for c in f['corr_plotted'])} "
              f"min corr purified {min(f['corr_purified']):.2f} glm_sd {f['glm_sd']:.3f}")
    for p, q in D["pairs"].items(): print(f"  pair {p:20s} sd raw {rng(q['sd_raw'])} pure {rng(q['sd_pure'])} gap% {rng([100*g for g in q['gap']])}")
    for s, m in D["mono"].items():
        if m: print("  mono", s, m)
print("\nH2 worst per rho:")
for rho in [0.0, 0.6, 0.9, -0.6, -0.9]:
    rows = [r for r in h2 if r["rho"] == rho]
    w = max(rows, key=lambda r: r["worst_rel"])
    print(f"  rho {rho:+.1f}: worst {w['design']} rel {w['worst_rel']:.4f} n_up {w['n_up']} ; max gap% {max(r['gap_pct'] for r in rows):.4f}; designs with violation {sum(r['n_up']>0 for r in rows)}")
