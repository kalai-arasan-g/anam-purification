"""Purify fitted ANAMs on any dataset and score plotted vs purified main effects against a GLM.

- Purification: for each fitted pair, weighted backfitting of the pair on bins of its two factors
  (exposure weights, real joint distribution); the additive parts move into the main effects.
  For a monotone factor the main effect is kept monotone (weighted isotonic projection);
  the unconstrained result is also recorded to measure any violation.
- Reference: a Poisson GLM with one coefficient per bin of every factor (same bins), fitted on the
  same training policies. Agreement A = 1 - ||c - g||^2 / ||g||^2 (exposure-weighted, centred curves);
  A = 1 is perfect, A < 0 is worse than a flat line.

Usage: python purify_generic.py <dataset> <out_dir>   e.g. ausprivauto outputs/out_ausprivauto
"""
import sys, glob, json, os
import numpy as np
from scipy import sparse
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import PoissonRegressor
from ds_config import prepare

ds, out = sys.argv[1], sys.argv[2]
P = prepare(ds)
Xr = P["X_train"].reset_index(drop=True)
y = np.asarray(P["y_train"], float); e = Xr["expo"].values.astype(float)
MONO = P["cfg"]["mono"]; CAT = set(P["cat_vars"])
NB = 40


def binning(v):
    x = Xr[v].values
    if v in CAT or len(np.unique(x)) <= NB:
        labels = np.unique(x)
        return np.searchsorted(labels, x), labels
    edges = np.unique(np.quantile(x.astype(float), np.linspace(0, 1, NB + 1)))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    centres = np.array([np.average(x[idx == k], weights=e[idx == k]) for k in range(len(edges) - 1)])
    return idx, centres


first = json.load(open(sorted(glob.glob(os.path.join(out, "seed*.json")))[0]))
names0 = list(np.load(sorted(glob.glob(os.path.join(out, "seed*.npz")))[0])["names"])
MAINS = [n for n in names0 if ":" not in n]
B = {v: binning(v) for v in MAINS}
W = {v: np.bincount(B[v][0], e, len(B[v][1])) for v in MAINS}


def binmean(v, z):
    return np.bincount(B[v][0], e * z, len(B[v][1])) / W[v]


def centred(v, c):
    w = W[v] / W[v].sum()
    return c - np.dot(w, c)


# ---------------- GLM reference on the same bins ----------------
cols, blocks, off = [], [], 0
for v in MAINS:
    idx, lab = B[v]
    blocks.append(sparse.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), len(lab))))
Xg = sparse.hstack(blocks).tocsr()
glm = PoissonRegressor(alpha=1e-6, max_iter=3000, tol=1e-8).fit(Xg, y / e, sample_weight=e)
GLM, k = {}, 0
for v in MAINS:
    n = len(B[v][1]); GLM[v] = centred(v, glm.coef_[k:k + n]); k += n


def agree(v, c):
    w = W[v] / W[v].sum(); g = GLM[v]
    return float(1 - np.dot(w, (c - g) ** 2) / np.dot(w, g ** 2))


def wcorr(v, c):
    w = W[v] / W[v].sum(); g = GLM[v]
    return float(np.dot(w, c * g) / np.sqrt(np.dot(w, c * c) * np.dot(w, g * g) + 1e-30))


def backfit(h, v1, v2, mono1=None, mono2=None, main=None, iters=300):
    i1, i2 = B[v1][0], B[v2][0]; n1, n2 = len(B[v1][1]), len(B[v2][1])
    a, b = np.zeros(n1), np.zeros(n2)
    proj = {}
    for v, m in ((v1, mono1), (v2, mono2)):
        if m: proj[v] = (IsotonicRegression(increasing=(m == "increasing")), binmean(v, main[v]))
    prev = np.inf
    for _ in range(iters):
        a = np.bincount(i1, e * (h - b[i2]), n1) / W[v1]
        if v1 in proj:
            iso, mb = proj[v1]; a = iso.fit_transform(np.arange(n1), mb + a, sample_weight=W[v1]) - mb
        b = np.bincount(i2, e * (h - a[i1]), n2) / W[v2]
        if v2 in proj:
            iso, mb = proj[v2]; b = iso.fit_transform(np.arange(n2), mb + b, sample_weight=W[v2]) - mb
        obj = np.sum(e * (h - a[i1] - b[i2]) ** 2)
        if prev - obj < 1e-12 * max(prev, 1): break
        prev = obj
    return a, b, obj


results = {}
for npz in sorted(glob.glob(os.path.join(out, "seed*.npz"))):
    seed = os.path.basename(npz)[4:-4]
    d = np.load(npz); names = list(d["names"]); C = d["comp_train"]
    col = {n: C[:, i].astype(float) for i, n in enumerate(names)}
    pairs = [n for n in names if ":" in n]
    main_c = {v: col[v].copy() for v in MAINS}      # constrained purification
    main_u = {v: col[v].copy() for v in MAINS}      # unconstrained
    pair_left, gap = {}, {}
    for pn in pairs:
        v1, v2 = pn.split(":")
        h = col[pn]
        au, bu, ou = backfit(h, v1, v2)
        main_u[v1] += au[B[v1][0]]; main_u[v2] += bu[B[v2][0]]
        ac, bc, oc = backfit(h, v1, v2, MONO.get(v1), MONO.get(v2), main_c)
        main_c[v1] += ac[B[v1][0]]; main_c[v2] += bc[B[v2][0]]
        pair_left[pn] = h - ac[B[v1][0]] - bc[B[v2][0]]
        tot = np.sum(e * (h - np.average(h, weights=e)) ** 2)
        gap[pn] = float((oc - ou) / tot)
    eta0 = d["bias"] + C.sum(1)
    eta1 = d["bias"] + sum(main_c.values()) + sum(pair_left.values())
    r = {"max_pred_change": float(np.abs(eta1 - eta0).max()), "main": {}, "pair": {}, "mono": {}}
    for v in MAINS:
        plotted = centred(v, binmean(v, col[v])); pure = centred(v, binmean(v, main_c[v]))
        r["main"][v] = {"A_plotted": agree(v, plotted), "A_purified": agree(v, pure),
                        "corr_plotted": wcorr(v, plotted), "corr_purified": wcorr(v, pure),
                        "plotted": plotted.tolist(), "purified": pure.tolist()}
    for pn in pairs:
        r["pair"][pn] = {"sd_raw": float(np.sqrt(np.cov(col[pn], aweights=e))),
                         "sd_pure": float(np.sqrt(np.cov(pair_left[pn], aweights=e))), "constrained_gap": gap[pn]}
    for v, m in MONO.items():
        if v in MAINS:
            cu = binmean(v, main_u[v]); cc = binmean(v, main_c[v])
            step = np.diff(cu) * (1 if m == "increasing" else -1)
            r["mono"][v] = {"in_pair": any(v in pn.split(":") for pn in pairs),
                            "unconstrained_worst_step_rel": float(max(0, -step.min()) / np.ptp(cu)),
                            "unconstrained_n_violations": int((step < -1e-9).sum()),
                            "constrained_ok": bool(np.all(np.diff(cc) * (1 if m == "increasing" else -1) >= -1e-9))}
    results[seed] = r

meta = {"dataset": ds, "mains": MAINS, "glm": {v: GLM[v].tolist() for v in MAINS},
        "labels": {v: [str(x) for x in B[v][1]] for v in MAINS}, "w": {v: (W[v] / W[v].sum()).tolist() for v in MAINS}}
json.dump({"meta": meta, "seeds": results}, open(os.path.join(out, "purified_generic.json"), "w"))

seeds = sorted(results, key=int)
print(f"== {ds}: seeds {seeds}; max prediction change {max(results[s]['max_pred_change'] for s in seeds):.1e}")
print(f"{'factor':12s} {'A plotted (median, min..max)':32s} {'A purified (median, min..max)':32s} {'seeds plotted corr<0':>20s}")
for v in MAINS:
    ap = [results[s]["main"][v]["A_plotted"] for s in seeds]; aq = [results[s]["main"][v]["A_purified"] for s in seeds]
    neg = sum(results[s]["main"][v]["corr_plotted"] < 0 for s in seeds)
    print(f"{v:12s} {np.median(ap):6.2f} ({min(ap):6.2f}..{max(ap):6.2f})        {np.median(aq):6.2f} ({min(aq):6.2f}..{max(aq):6.2f})        {neg:>6d}/{len(seeds)}")
for pn in results[seeds[0]]["pair"]:
    sr = [results[s]["pair"][pn]["sd_raw"] for s in seeds if pn in results[s]["pair"]]
    sp = [results[s]["pair"][pn]["sd_pure"] for s in seeds if pn in results[s]["pair"]]
    print(f"pair {pn:22s} sd raw {min(sr):.2f}..{max(sr):.2f}  purified {min(sp):.2f}..{max(sp):.2f}")
for s in seeds:
    if results[s]["mono"]: print("mono", s, results[s]["mono"])
