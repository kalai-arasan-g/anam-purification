"""Summarise pilot results: faithfulness, stability, monotonicity, accuracy; draw figures."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW, PUR, INK, INK2, GRID = "#eb6834", "#2a78d6", "#0b0b0b", "#52514e", "#e1e0d9"
G = 50
WM = np.full(G, 1 / G)


def F(est, tru, w):
    v = (w * (tru - (w * tru).sum()) ** 2).sum()
    return 1 - (w * (est - tru) ** 2).sum() / v


def wcorr(a, b, w):
    a, b = a - (w * a).sum(), b - (w * b).sum()
    return (w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum())


def summarise(scen):
    d = np.load(f"results_{scen}.npz")
    meta = json.load(open(f"meta_{scen}.json"))
    S = d["raw_main"].shape[0]
    out = {"scenario": scen, "rho": meta["rho"], "seeds": S, "main": {}, "pair": {}}
    for j in range(8):
        tru = d["true_pur_main"][j]
        rng_t = np.ptp(tru)
        row = {}
        for lab, key in [("raw", "raw_main"), ("purified", "pur_main"), ("mono_purified", "mpur_main")]:
            C = d[key][:, j]
            f = np.array([F(C[s], tru, WM) for s in range(S)])
            sd = C.std(0, ddof=1)
            row[lab] = {"F_mean": float(f.mean()), "F_sd": float(f.std(ddof=1)),
                        "F_min": float(f.min()),
                        "stability": float((WM * sd).sum() / rng_t),       # mean pointwise SD / true range
                        "neg_corr_seeds": int(sum(wcorr(C[s], tru, WM) < 0 for s in range(S))),
                        "range_mean": float(np.ptp(C, axis=1).mean())}
        row["true_range"] = float(rng_t)
        out["main"][f"X{j + 1}"] = row
    names = ["X3:X4", "X5:X6", "X7:X8"]
    for i, nm in enumerate(names):
        W = d["W"][i]
        tru = d["true_pur_pair"][i]
        rng_t = np.ptp(tru)
        row = {}
        for lab, key in [("raw", "raw_pair"), ("purified", "pur_pair")]:
            C = d[key][:, i]
            f = np.array([F(C[s].ravel(), tru.ravel(), W.ravel()) for s in range(S)])
            sd = C.std(0, ddof=1)
            row[lab] = {"F_mean": float(f.mean()), "F_sd": float(f.std(ddof=1)),
                        "stability": float((W * sd).sum() / rng_t),
                        "range_mean": float(np.ptp(C.reshape(S, -1), axis=1).mean())}
        out["pair"][nm] = row
    # monotonicity of X3 main after unconstrained purification + constrained gap
    viol = lambda c: float(max(0.0, np.diff(c).max()))      # largest increase (X3 must decrease)
    tot = float((d["W"][0] * (d["true_pair"][0] - (d["W"][0] * d["true_pair"][0]).sum()) ** 2).sum())
    out["mono_X3"] = {
        "raw_max_increase": [viol(c) for c in d["raw_main"][:, 2]],
        "pur_max_increase": [viol(c) for c in d["pur_main"][:, 2]],
        "mpur_max_increase": [viol(c) for c in d["mpur_main"][:, 2]],
        "true_pur_max_increase": viol(d["true_pur_main"][2]),
        "gap_rel_fitted": [float((m[0] - u[0]) / tot) for u, m in zip(d["obj"], d["mobj"])],
        "gap_rel_truth": float((d["true_mobj"][0] - d["true_obj"][0]) / tot),
    }
    devs = np.array([r["test_dev"] for r in meta["runs"]])
    out["test_dev"] = {"mean": float(devs.mean()), "sd": float(devs.std(ddof=1)),
                       "oracle": meta["oracle_test_dev"]}
    out["train_secs_mean"] = float(np.mean([r["secs"] for r in meta["runs"]]))
    return out, d


def fig_mains(d, scen, title):
    xg = d["xg"]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 6.2), sharex=True)
    for ax, j in zip(axs.ravel(), range(2, 8)):
        for s in range(d["raw_main"].shape[0]):
            ax.plot(xg, d["raw_main"][s, j], color=RAW, lw=1, alpha=.55)
            ax.plot(xg, d["pur_main"][s, j], color=PUR, lw=1, alpha=.55)
        ax.plot(xg, d["true_pur_main"][j], color=INK, lw=2, ls=(0, (4, 3)))
        ax.set_title(f"Main effect of X{j + 1}", fontsize=10.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=.6); ax.tick_params(colors=INK2, labelsize=8.5)
        for sp in ax.spines.values(): sp.set_color("#c3c2b7")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=RAW, lw=2), Line2D([], [], color=PUR, lw=2),
                Line2D([], [], color=INK, lw=2, ls=(0, (4, 3)))],
               ["ANAM as fitted (one line per seed)", "After purification (one line per seed)",
                "True purified effect"], loc="lower center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(title, x=.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, .06, 1, .97))
    fig.savefig(f"fig_mains_{scen}.png", dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def fig_pair(d, scen):
    """X7:X8 interaction: truth, two raw seeds, purified same seeds."""
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": .35})
    tru = d["true_pur_pair"][2]
    vmax = np.abs(np.concatenate([tru.ravel(), d["raw_pair"][0, 2].ravel(), d["pur_pair"][0, 2].ravel()])).max()
    for ax, M, t in zip(axs, [tru, d["raw_pair"][0, 2], d["pur_pair"][0, 2]],
                        ["True purified X7:X8", "ANAM as fitted (seed 0)", "After purification (seed 0)"]):
        im = ax.imshow(M.T, origin="lower", extent=[-1, 1, -1, 1], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(t, fontsize=10, loc="left", color=INK); ax.set_xlabel("X7", fontsize=9); ax.set_ylabel("X8", fontsize=9)
        ax.tick_params(labelsize=8, colors=INK2)
    fig.colorbar(im, ax=axs, shrink=.85, label="log-scale effect")
    fig.savefig(f"fig_pair_{scen}.png", dpi=150, facecolor="#fcfcfb", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    allres = {}
    for scen, title in [("indep", "Independent covariates: purification recovers the true main effects"),
                        ("corr", "Correlated pairs (ρ = 0.6): same result under joint-weight purification")]:
        r, d = summarise(scen)
        allres[scen] = r
        fig_mains(d, scen, title)
        fig_pair(d, scen)
    json.dump(allres, open("metrics.json", "w"), indent=1)
    for scen, r in allres.items():
        print(f"\n== {scen}  test dev {r['test_dev']}  ")
        for v, row in r["main"].items():
            print(v, " ".join(f"{k}: F={row[k]['F_mean']:.2f}±{row[k]['F_sd']:.2f} stab={row[k]['stability']:.3f} neg={row[k]['neg_corr_seeds']}"
                             for k in ("raw", "purified", "mono_purified")))
        for v, row in r["pair"].items():
            print(v, " ".join(f"{k}: F={row[k]['F_mean']:.2f}±{row[k]['F_sd']:.2f} stab={row[k]['stability']:.3f} rng={row[k]['range_mean']:.2f}"
                             for k in ("raw", "purified")))
        m = r["mono_X3"]
        print("mono X3: raw inc", max(m["raw_max_increase"]), "pur inc", max(m["pur_max_increase"]),
              "mpur inc", max(m["mpur_max_increase"]), "true pur inc", m["true_pur_max_increase"],
              "gap fitted", max(m["gap_rel_fitted"]), "gap truth", m["gap_rel_truth"])
