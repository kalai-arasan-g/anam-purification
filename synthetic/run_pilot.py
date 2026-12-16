"""Synthetic study: fit the ANAM-style model with N seeds for one scenario and save grid-evaluated
components and their purifications to results_<scenario>.npz (in the current directory).

Usage: python run_pilot.py <scenario> <rho> <n_seeds> [phi]   e.g. python ../run_pilot.py indep 0 10
"""
import sys, time, json
import numpy as np
import jax.numpy as jnp
from anam_pilot import (simulate, train, centring_offsets, predict_eta, components, purify_pair,
                        TRUE_MAIN, TRUE_PAIR, PAIRS, P)

G = 50
XG = (-1 + (2 * np.arange(G) + 1) / G).astype(np.float32)   # quantile midpoints of U(-1,1)
WM = np.full(G, 1 / G)                                       # marginal weights (exactly uniform)


def joint_weights(X, j, k):
    H, _, _ = np.histogram2d(X[:, j], X[:, k], bins=G, range=[[-1, 1], [-1, 1]])
    H = H + 1e-9
    return H / H.sum()


def gamma_dev(y, eta):
    mu = np.exp(eta)
    return float(2 * np.mean(-np.log(y / mu) + (y - mu) / mu))


def grid_components(p, off):
    """main: (P, G) ; pair: (3, G, G), centred by training means."""
    Xm = np.tile(XG[:, None], (1, P))
    c = components(p, jnp.asarray(Xm))
    mains = np.stack([np.asarray(c[f"s{j}"]) - off[f"s{j}"] for j in range(P)])
    A, B = np.meshgrid(XG, XG, indexing="ij")
    pairs = []
    for j, k in PAIRS:
        Xp = np.zeros((G * G, P), np.float32)
        Xp[:, j], Xp[:, k] = A.ravel(), B.ravel()
        cp = components(p, jnp.asarray(Xp))
        pairs.append(np.asarray(cp[f"h{j}{k}"]).reshape(G, G) - off[f"h{j}{k}"])
    return mains, np.stack(pairs)


def purify_all(mains, pairs, Ws, mono):
    m2, p2, objs = mains.copy(), pairs.copy(), []
    for i, (j, k) in enumerate(PAIRS):
        mj = "dec" if (mono and j == 2) else None
        sj, sk, H, _, obj = purify_pair(pairs[i], Ws[i], mains[j], mains[k], mono_j=mj)
        m2[j], m2[k], p2[i] = sj, sk, H
        objs.append(obj)
    return m2, p2, objs


def truth_grid():
    mains = np.zeros((P, G))
    for j, f in TRUE_MAIN.items():
        v = f(XG.astype(float)); mains[j] = v - (WM * v).sum()
    A, B = np.meshgrid(XG.astype(float), XG.astype(float), indexing="ij")
    pairs = np.stack([TRUE_PAIR[pr](A, B) for pr in PAIRS])
    return mains, pairs


def run(scen, rho, phi, seeds, n=50_000, data_seed=2026):
    X, y = simulate(n, phi, rho, data_seed)
    idx = np.random.default_rng(data_seed).permutation(n)
    tr, va, te = idx[:int(.6 * n)], idx[int(.6 * n):int(.8 * n)], idx[int(.8 * n):]
    Wjoint = [joint_weights(X[tr], j, k) for j, k in PAIRS]
    Wprod = [np.outer(WM, WM) for _ in PAIRS]
    W = Wprod if rho == 0 else Wjoint
    tm, tp = truth_grid()
    out = {"true_main": tm, "true_pair": tp}
    out["true_pur_main"], out["true_pur_pair"], out["true_obj"] = purify_all(tm, tp, W, False)
    out["true_mpur_main"], out["true_mpur_pair"], out["true_mobj"] = purify_all(tm, tp, W, True)
    out["true_prodpur_main"], _, _ = purify_all(tm, tp, Wprod, False)
    keys = ["raw_main", "raw_pair", "pur_main", "pur_pair", "mpur_main", "mpur_pair", "obj", "mobj", "prodpur_main"]
    res = {k: [] for k in keys}
    meta = []
    for s in seeds:
        t0 = time.time()
        p, vbest, ep = train(X[tr], y[tr], X[va], y[va], seed=s)
        off = centring_offsets(p, X[tr])
        mains, pairs = grid_components(p, off)
        pm, pp, obj = purify_all(mains, pairs, W, False)
        mm, mp, mobj = purify_all(mains, pairs, W, True)
        prm, _, _ = purify_all(mains, pairs, Wprod, False)
        for k, v in zip(keys, [mains, pairs, pm, pp, mm, mp, obj, mobj, prm]):
            res[k].append(v)
        eta = predict_eta(p, X[te], off)
        meta.append({"seed": s, "epochs": ep, "val_nll": vbest, "test_dev": gamma_dev(y[te], eta),
                     "secs": round(time.time() - t0, 1)})
        print(scen, meta[-1], flush=True)
    # oracle deviance on test set
    eta_true = (TRUE_MAIN[0](X[te, 0]) + TRUE_MAIN[1](X[te, 1])
                + sum(TRUE_PAIR[pr](X[te, pr[0]], X[te, pr[1]]) for pr in PAIRS))
    out.update({k: np.array(v) for k, v in res.items()})
    np.savez_compressed(f"results_{scen}.npz", xg=XG, W=np.array(W), **out)
    json.dump({"scenario": scen, "rho": rho, "phi": phi, "runs": meta,
               "oracle_test_dev": gamma_dev(y[te], eta_true)}, open(f"meta_{scen}.json", "w"), indent=1)


if __name__ == "__main__":
    scen, rho, nseed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    phi = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    run(scen, rho, phi=phi, seeds=range(nseed))
