#!/usr/bin/env bash
# Real-data study with the authors' ANAM code. Use the environment in environment/requirements-tf.txt.
# Before running: bash third_party/fetch_anam.sh, and export the CASdatasets data (see data/README.md).
# Approximate time on 2 CPU cores: beMTPL97 ~2 h, ausprivauto ~1 h, freMTPL2 ~5 h.
set -euo pipefail
cd "$(dirname "$0")"

# beMTPL97: reproduction with the authors' selected terms, 10 seeds
for s in 0 1 2 3 4 5 6 7 8 2000; do python repro_bemtpl.py $s; done

# ausprivauto0405: authors' pair selection (stage 2), then 12 seeds (two fail the convergence rule)
python anam_generic.py ausprivauto select
for s in 0 1 2 3 4 5 6 7 8 9 10 2000; do python anam_generic.py ausprivauto fit $s; done
# hyperparameter sensitivity: Table E.1 rows 3 and 5
for s in 0 1 2 3; do python anam_generic.py ausprivauto fit $s 3; done
for s in 0 1 2;   do python anam_generic.py ausprivauto fit $s 5; done

# freMTPL2: pair selection on a 150,000-policy subsample, then 6 seeds (about 20-60 min each)
python anam_generic.py fremtpl2 select
for s in 0 1 2 3 4 2000; do python anam_generic.py fremtpl2 fit $s; done

# convergence rule (training loss within 1% of the median); failed fits are moved aside
python convergence_check.py --move

# purification and GLM cross-check
python purify_generic.py bemtpl97    outputs/out_bemtpl97
python purify_generic.py fremtpl2    outputs/out_fremtpl2
python purify_generic.py ausprivauto outputs/out_ausprivauto
python purify_generic.py ausprivauto outputs/out_ausprivauto_hp3
python purify_generic.py ausprivauto outputs/out_ausprivauto_hp5
python purify_generic.py ausprivauto outputs/out_ausprivauto/not_converged
