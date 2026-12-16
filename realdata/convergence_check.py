"""Training Poisson loss of every saved fit, and the convergence rule used in the paper.

A fit is flagged as not converged if its training loss is more than 1% above the median
training loss of all fits of the same dataset and configuration. Only training data are used.
Writes outputs/convergence.json. With --move, fits that fail the rule are moved into a
'not_converged' subfolder, so that purify_generic.py uses converged fits only.
Usage: python convergence_check.py [--move]
"""
import glob, json, os, shutil, sys
import numpy as np
from ds_config import prepare, OUTPUTS

GROUPS = {"bemtpl97": ["out_bemtpl97"], "ausprivauto": ["out_ausprivauto", "out_ausprivauto/not_converged"],
          "fremtpl2": ["out_fremtpl2"], "ausprivauto_hp3": ["out_ausprivauto_hp3", "out_ausprivauto_hp3/not_converged"],
          "ausprivauto_hp5": ["out_ausprivauto_hp5"]}
GROUPS = {g: [os.path.join(OUTPUTS, d) for d in ds] for g, ds in GROUPS.items()}
res = {}
for g, dirs in GROUPS.items():
    P = prepare(g.split("_hp")[0]); y = np.asarray(P["y_train"], float)
    rows = []
    for d in dirs:
        for f in glob.glob(f"{d}/seed*.npz"):
            z = np.load(f); mu = z["expo_train"] * np.exp(z["bias"] + z["comp_train"].sum(1))
            js = json.load(open(f[:-4] + ".json"))
            rows.append({"seed": os.path.basename(f)[4:-4], "dir": os.path.relpath(d, OUTPUTS), "train_loss": float(np.mean(mu - y * np.log(mu))),
                         "test_nll": js["test_nll"], "epochs": js.get("epochs")})
    if not rows: continue
    med = float(np.median([r["train_loss"] for r in rows]))
    for r in rows:
        r["rel_to_median"] = r["train_loss"] / med - 1
        r["converged"] = r["rel_to_median"] <= 0.01
    res[g] = {"median_train_loss": med, "fits": sorted(rows, key=lambda r: int(r["seed"]))}
    bad = [r for r in rows if not r["converged"]]
    print(f"{g}: {len(rows)} fits, {len(bad)} not converged",
          [(r['seed'], f"{100*r['rel_to_median']:.1f}%", r['epochs']) for r in bad],
          "| max rel among converged %.2f%%" % (100 * max(r['rel_to_median'] for r in rows if r['converged'])))
json.dump(res, open(os.path.join(OUTPUTS, "convergence.json"), "w"), indent=1)

if "--move" in sys.argv:
    for g, v in res.items():
        for r in v["fits"]:
            if not r["converged"] and not r["dir"].endswith("not_converged"):
                src = os.path.join(OUTPUTS, r["dir"]); dst = os.path.join(src, "not_converged")
                os.makedirs(dst, exist_ok=True)
                for ext in (".npz", ".json"):
                    shutil.move(os.path.join(src, f"seed{r['seed']}{ext}"), os.path.join(dst, f"seed{r['seed']}{ext}"))
                print(f"moved {g} seed {r['seed']} to {os.path.relpath(dst, OUTPUTS)}")
