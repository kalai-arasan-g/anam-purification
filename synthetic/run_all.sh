#!/usr/bin/env bash
# Synthetic study: five scenarios x 10 seeds (about 25 s per fit on 2 CPU cores).
# Use the environment in environment/requirements-jax.txt.
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p outputs; cd outputs
python ../run_pilot.py indep   0   10      # independent covariates, phi = 1
python ../run_pilot.py corr    0.6 10      # correlated pairs, rho = 0.6
python ../run_pilot.py corr03  0.3 10
python ../run_pilot.py corr09  0.9 10
python ../run_pilot.py hinoise 0   10 5    # high noise, phi = 5
python ../analyze.py                       # Tables 1-2 and synthetic figures (indep, corr)
python ../robust_summary.py                # Table 8 (all five scenarios)
