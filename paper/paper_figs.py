"""Figures for the manuscript, styled for Insurance: Mathematics and Economics (Elsevier).

All figures are vector PDF, drawn at the text width of the elsarticle preprint layout
(390 pt = 137 mm, close to Elsevier's 1.5-column width of 140 mm), so that the printed
text is 7-9 pt. Fonts are Computer Modern to match the manuscript. There are no titles
inside the figures; captions are in main.tex. Colours (Okabe-Ito vermillion and blue)
are safe for colour-vision deficiency, and every series also differs by line style,
marker or panel row, so the figures can be read in greyscale.

Usage:  python paper/paper_figs.py
Inputs (in results/):
  numbers.json                 real-data curves and metrics (paper/paper_numbers.py)
  synthetic_mains_indep.npz    synthetic main-effect curves, independent scenario, 10 seeds
  synthetic_pair_seed0.npy     X7:X8 interaction surfaces on the plotting raster, seed 0
The two synthetic files hold the curves and surfaces of the fits reported in the paper
(synthetic/run_pilot.py, independent scenario); they reproduce Table 1 exactly.
Output: results/figures/*.pdf
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent.parent / "results"
OUT = HERE / "figures"

WIDTH = 390 / 72.27            # elsarticle preprint \textwidth in inches
RAW, PUR, REF, TRUE, GREY = "#D55E00", "#0072B2", "#000000", "#000000", "#7F7F7F"
DASH = (0, (4, 1.6))           # line style of the effect "as plotted"
TDASH = (0, (2.2, 1.4))        # line style of the true (target) effect

STYLE = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.titlelocation": "left", "axes.titlepad": 3,
    "legend.frameon": False, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}
plt.rcParams.update(STYLE)


def letter(ax, s, dx=-0.30, dy=1.04):
    """Part label such as (a), placed outside the top-left corner of an axes."""
    ax.text(dx, dy, f"({s})", transform=ax.transAxes, fontsize=9, family="cmb10",
            ha="left", va="bottom")


def zero_line(ax):
    ax.axhline(0, color=GREY, lw=0.5, zorder=0)


def load_numbers():
    return json.load(open(HERE / "numbers.json"))


def curves(N, ds, v, seed):
    f = N[ds]["factors"][v]
    lab = f["labels"]
    try:
        x = np.array(lab, float)
    except ValueError:
        x = lab
    return x, np.array(f["plotted"][seed]), np.array(f["purified"][seed]), np.array(f["glm"])


# ---------------------------------------------------------------- Figure 1
def fig_synthetic_mains(d):
    xg = d["xg"]
    fig, axs = plt.subplots(2, 6, figsize=(WIDTH, 2.75), sharex=True, sharey="col")
    for c, j in enumerate(range(2, 8)):
        for r, key, col in [(0, "raw_main", RAW), (1, "pur_main", PUR)]:
            ax = axs[r, c]
            for s in range(d[key].shape[0]):
                ax.plot(xg, d[key][s, j], color=col, lw=0.6, alpha=0.75)
            ax.plot(xg, d["true_pur_main"][j], color=TRUE, lw=1.1, ls=TDASH)
            ax.set_xticks([-1, 0, 1])
            ax.locator_params(axis="y", nbins=3)
        axs[0, c].set_title(f"$X_{j + 1}$", loc="center")
        axs[1, c].set_xlabel(f"$x_{j + 1}$")
    fig.supylabel("effect on log mean", fontsize=9, x=0.01)
    letter(axs[0, 0], "a", dx=-0.55, dy=1.02)
    letter(axs[1, 0], "b", dx=-0.55, dy=1.02)
    fig.legend([Line2D([], [], color=RAW, lw=1.2), Line2D([], [], color=PUR, lw=1.2),
                Line2D([], [], color=TRUE, lw=1.1, ls=TDASH)],
               ["(a) as fitted, 10 seeds", "(b) after purification, 10 seeds", "true purified effect"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=2.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.4, h_pad=0.6)
    return fig


# ---------------------------------------------------------------- Figure 2
def fig_synthetic_pair(P):
    fig = plt.figure(figsize=(WIDTH, 1.95))
    w, gap, x0 = 0.21, 0.075, 0.07
    axs = [fig.add_axes([x0 + i * (w + gap), 0.22, w, 0.66]) for i in range(3)]
    cax = fig.add_axes([x0 + 3 * w + 2 * gap + 0.03, 0.22, 0.015, 0.66])
    vmax = float(np.abs(P).max())
    titles = ["true, purified", "fitted, as plotted", "fitted, purified"]
    for k, (ax, M, t) in enumerate(zip(axs, P, titles)):
        # rows of M run from X8 = 1 (top) to X8 = -1 (bottom)
        im = ax.imshow(M, origin="upper", extent=[-1, 1, -1, 1], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        letter(ax, "abc"[k], dx=0.0, dy=1.03)
        ax.text(0.19, 1.03, t, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")
        ax.set_xlabel("$X_7$")
        ax.set_ylabel("$X_8$", labelpad=1)
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        for sp in ax.spines.values():
            sp.set_visible(True)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.set_label("effect on log mean", fontsize=8)
    return fig


# ---------------------------------------------------------------- Figures 3 and 5
def main_panel_fig(N, ds, seed, panels, labels, ncol, height):
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(WIDTH, height))
    axs = np.atleast_1d(axs).ravel()
    for ax, v in zip(axs, panels):
        x, p, q, g = curves(N, ds, v, seed)
        if isinstance(x, list):
            xs = np.arange(len(x)); bw = 0.26
            ax.bar(xs - bw, p, bw, color="white", edgecolor=RAW, hatch="/////", lw=0.8)
            ax.bar(xs, q, bw, color=PUR)
            ax.bar(xs + bw, g, bw, color="#4D4D4D")
            ax.set_xticks(xs, x)
        else:
            ax.plot(x, p, color=RAW, lw=1.1, ls=DASH)
            ax.plot(x, q, color=PUR, lw=1.3)
            ax.plot(x, g, "o", color=REF, ms=2.2, zorder=3)
        zero_line(ax)
        ax.locator_params(axis="y", nbins=4)
        ax.set_xlabel(labels[v])
    for ax in axs[len(panels):]:
        ax.axis("off")
    for i in range(0, len(axs), ncol):
        axs[i].set_ylabel("effect on log frequency")
    fig.legend([Line2D([], [], color=RAW, lw=1.1, ls=DASH), Line2D([], [], color=PUR, lw=1.3),
                Line2D([], [], color=REF, marker="o", ls="none", ms=3)],
               ["ANAM, as plotted (centred)", "ANAM, after purification", "binned Poisson GLM"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=2.4)
    fig.tight_layout(rect=(0, 0.1 if nrow == 1 else 0.065, 1, 1), w_pad=0.6, h_pad=0.8)
    return fig


def fig_bemtpl_mains(N):
    return main_panel_fig(N, "bemtpl97", "2000", ["ageph", "power", "fuel", "lat", "long", "agec"],
                          {"ageph": "policyholder age (years)", "power": "vehicle power (kW)",
                           "fuel": "fuel type", "lat": "latitude (degrees)",
                           "long": "longitude (degrees)", "agec": "vehicle age (years)"},
                          ncol=3, height=3.55)


def fig_fremtpl2_mains(N):
    return main_panel_fig(N, "fremtpl2", "2000", ["BonusMalus", "VehAge", "DrivAge", "VehPower"],
                          {"BonusMalus": "bonus-malus level", "VehAge": "vehicle age (years)",
                           "DrivAge": "driver age (years)", "VehPower": "vehicle power (class)"},
                          ncol=4, height=1.95)


# ---------------------------------------------------------------- Figure 4
def fig_bemtpl_seeds(N):
    seeds = N["bemtpl97"]["seeds"]
    lab = {"ageph": "policyholder age", "power": "vehicle power (kW)",
           "agec": "vehicle age (years)", "lat": "latitude"}
    fig, axs = plt.subplots(2, 4, figsize=(WIDTH, 3.15), sharex="col")
    for c, v in enumerate(["ageph", "power", "agec", "lat"]):
        for s in seeds:
            x, p, q, g = curves(N, "bemtpl97", v, s)
            axs[0, c].plot(x, p, color=RAW, lw=0.7, ls=DASH, alpha=0.85)
            axs[1, c].plot(x, q, color=PUR, lw=0.7, alpha=0.85)
        for r in range(2):
            axs[r, c].plot(x, g, "o", color=REF, ms=1.8, zorder=3)
            zero_line(axs[r, c])
            axs[r, c].locator_params(axis="y", nbins=4)
        axs[1, c].set_xlabel(lab[v])
    fig.supylabel("effect on log frequency", fontsize=9, x=0.01)
    letter(axs[0, 0], "a", dx=-0.40, dy=1.07)
    letter(axs[1, 0], "b", dx=-0.40, dy=1.07)
    fig.legend([Line2D([], [], color=RAW, lw=1.1, ls=DASH), Line2D([], [], color=PUR, lw=1.1),
                Line2D([], [], color=REF, marker="o", ls="none", ms=3)],
               [f"(a) as plotted, {len(seeds)} seeds", f"(b) after purification, {len(seeds)} seeds",
                "binned Poisson GLM"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=2.4)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=0.6, h_pad=0.8)
    return fig


# ---------------------------------------------------------------- Figure 6
def fig_gap_summary(N):
    sets = [("bemtpl97", "beMTPL97"), ("ausprivauto", "ausprivauto0405"), ("fremtpl2", "freMTPL2")]
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    for ax, (ds, title) in zip(axs, sets):
        F = N[ds]["factors"]
        rows = sorted(F.items(), key=lambda kv: (kv[1]["in_pair"], np.median(kv[1]["gap_plotted"])))
        for y, (v, f) in enumerate(rows):
            gp, gq = np.median(f["gap_plotted"]), np.median(f["gap_purified"])
            if f["in_pair"]:
                ax.plot([gp, gq], [y, y], color="#BFBFBF", lw=1.2, zorder=1)
                ax.plot(gp, y, "o", ms=4, mfc="white", mec=RAW, mew=1.0, zorder=3)
                ax.plot(gq, y, "o", ms=4, color=PUR, zorder=3)
            else:
                ax.plot(gq, y, "D", ms=3.4, color=GREY, zorder=3)
        ax.set_yticks(range(len(rows)), [v + ("" if f["in_pair"] else "$^{*}$") for v, f in rows])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xscale("log"); ax.set_xlim(0.003, 1.5)
        ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.axvline(0.1, color=GREY, lw=0.6, ls=":", zorder=0)
        ax.set_title(title)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("RMS gap from GLM")
    fig.legend([Line2D([], [], marker="o", ls="none", ms=4, mfc="white", mec=RAW, mew=1.0),
                Line2D([], [], marker="o", ls="none", ms=4, color=PUR),
                Line2D([], [], marker="D", ls="none", ms=3.4, color=GREY)],
               ["as plotted", "after purification", "$^{*}$control (in no interaction)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    return fig


def make_all():
    N = load_numbers()
    d = np.load(HERE / "synthetic_mains_indep.npz")
    P = np.load(HERE / "synthetic_pair_seed0.npy")
    return {
        "fig_synthetic_mains": fig_synthetic_mains(d),
        "fig_synthetic_pair": fig_synthetic_pair(P),
        "fig_bemtpl_mains": fig_bemtpl_mains(N),
        "fig_bemtpl_seeds": fig_bemtpl_seeds(N),
        "fig_fremtpl2_mains": fig_fremtpl2_mains(N),
        "fig_gap_summary": fig_gap_summary(N),
    }


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, fig in make_all().items():
        fig.savefig(OUT / f"{name}.pdf")
        plt.close(fig)
    print("figures written to", OUT)
