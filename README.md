# Purifying neural additive models for insurance pricing

Code and results for the paper

> **Purifying neural additive models for insurance pricing: identifiable and stable rating factor effects.**
> Kalaiarasan G, Amrita School of Artificial Intelligence, Coimbatore, Amrita Vishwa Vidyapeetham, India.
> Submitted to *Insurance: Mathematics and Economics*, 2026.

Neural additive models with pairwise interactions are attractive for pricing because every term can be
plotted. Using the authors' own code for the Actuarial Neural Additive Model (ANAM;
[Laub, Pho and Wong, 2026](https://doi.org/10.1016/j.insmatheco.2026.103270)) on three public motor
portfolios, we show that the plotted shape functions can be misleading even when the predictions are
accurate, and that exposure-weighted purification of the fitted model corrects them without changing
any prediction. This repository contains everything needed to reproduce the results.

## What the code does

- **Synthetic study** (`synthetic/`): a compact ANAM-style model in JAX, fitted to the data generator of
  Laub et al. (2026), with purification and a monotone version of purification. Five scenarios
  (independence, correlation 0.3 / 0.6 / 0.9, high noise), 10 seeds each.
- **Real data** (`realdata/`): the authors' ANAM code on beMTPL97, freMTPL2 and ausprivauto0405
  (TensorFlow 2.15), several seeds per portfolio, a convergence check, exposure-weighted purification
  under the observed joint distribution of the rating factors, and a binned Poisson GLM as an
  independent cross-check.
- **Paper outputs** (`paper/`): scripts that compute every number quoted in the manuscript
  (`results/numbers.json`) and draw every figure (`results/figures/`).

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | R script to export the three portfolios from CASdatasets; see `data/README.md` |
| `third_party/` | Script that downloads the authors' ANAM code at a pinned commit; see `third_party/README.md` |
| `synthetic/` | `anam_pilot.py` (data generator, model, purification), `run_pilot.py`, `analyze.py`, `robust_summary.py`, `run_all.sh` |
| `realdata/` | `ds_config.py` (data preparation), `repro_bemtpl.py`, `anam_generic.py`, `convergence_check.py`, `purify_generic.py`, `run_all.sh` |
| `paper/` | `paper_numbers.py`, `paper_figs.py` |
| `results/` | Final numbers, convergence record, synthetic curves used for Figures 1 and 2, and the figures used in the manuscript |
| `environment/` | Pinned Python requirements for the two environments |

## How to reproduce

The work uses two Python environments, because the authors' code needs TensorFlow 2.15 (Keras 2),
which supports Python up to 3.11.

```bash
# 1. Environments
python3.11 -m venv .venv-tf  && .venv-tf/bin/pip install -r environment/requirements-tf.txt
python3    -m venv .venv-jax && .venv-jax/bin/pip install -r environment/requirements-jax.txt

# 2. Data: run data/export_casdatasets.R in R from the data/ folder (writes data/casdata_export/)

# 3. Authors' ANAM code at the pinned commit
bash third_party/fetch_anam.sh

# 4. Synthetic study (about 25 minutes on 2 CPU cores)
source .venv-jax/bin/activate && bash synthetic/run_all.sh && deactivate

# 5. Real-data study (about 8 hours on 2 CPU cores, most of it freMTPL2)
source .venv-tf/bin/activate && bash realdata/run_all.sh && deactivate

# 6. Numbers and figures for the paper
source .venv-jax/bin/activate
python paper/paper_numbers.py   # writes results/numbers.json
python paper/paper_figs.py      # writes results/figures/*.pdf
```

The real-data runs can be done in parts; each fit writes its own files to `realdata/outputs/`.

## Where each result comes from

| Manuscript item | Produced by |
| --- | --- |
| Tables 1, 2 and Figures 1, 2 (synthetic faithfulness and stability) | `synthetic/run_all.sh`, then `paper/paper_numbers.py`, `paper/paper_figs.py` |
| Table 3 (monotonicity under dependence, true functions) | `paper/paper_numbers.py` |
| Table 4 (reproduction of ANAM on beMTPL97) | `realdata/repro_bemtpl.py` |
| Tables 5, 6, 7 and Figures 3 to 6 (real-data results) | `realdata/run_all.sh`, then the two `paper/` scripts |
| Table 8 (synthetic robustness) | `synthetic/robust_summary.py` |
| Hyperparameter sensitivity and non-converged fits (Section 5.11) | `realdata/anam_generic.py ... fit <seed> <row>`, `realdata/convergence_check.py` |

## Notes

- **Convergence rule.** A fit is treated as not converged if its training loss is more than 1% above the
  median training loss of the fits of the same portfolio and configuration. Only training data are used.
  `convergence_check.py --move` moves such fits into a `not_converged/` subfolder. In our runs, 3 of 19
  ausprivauto0405 fits failed the rule; no beMTPL97 or freMTPL2 fit did. `results/convergence.json`
  lists every fit.
- **Hyperparameters.** All main real-data fits use the best configuration reported in Table E.1 of
  Laub et al. (2026). Rows 3 and 5 of that table are used for the sensitivity check.
- **Purification.** `purify_generic.py` works on the fitted components only, so it can be applied to any
  fitted additive model with pairwise interactions. Factors are binned (distinct values if at most 40,
  otherwise 40 quantile bins); weights are policy exposures.
- **Reproducibility.** Seeds are fixed, but results of neural network training can differ slightly
  between machines and library versions. The numbers in `results/` are the ones reported in the paper.
  `results/synthetic_mains_indep.npz` and `results/synthetic_pair_seed0.npy` hold the curves and
  interaction surfaces of the reported synthetic fits (independent scenario), from which Figures 1
  and 2 are drawn; they reproduce Table 1 exactly. A fresh run of `synthetic/run_all.sh` gives fits
  that are close to, but not identical with, these.
- **Figures.** `paper/paper_figs.py` writes vector PDFs at the text width of the elsarticle preprint
  layout (137 mm), with Computer Modern fonts, colour-blind-safe colours and line styles that remain
  readable in greyscale.
- **Third-party code.** The ANAM repository has no licence file, so its code is downloaded at run time
  and not included here.

## Citation

See `CITATION.cff`. Please also cite Laub, Pho and Wong (2026) for ANAM and Dutang and Charpentier
for CASdatasets.

## Licence

MIT, see `LICENSE`. This covers the code in this repository only, not the third-party code or the data.
