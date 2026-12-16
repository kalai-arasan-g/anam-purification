#!/usr/bin/env bash
# Download the authors' Actuarial NAM code at the exact commit used in the paper,
# then extract the code cells of their beMTPL97 notebook into beMTPL97_code.py.
# The ANAM repository has no licence file, so its code is not redistributed here.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=a8ce9b6572e23a7e92783ff31b79a93b4c9da353
if [ ! -d Actuarial-NAM ]; then
  git clone https://github.com/tupho289/Actuarial-NAM.git
fi
git -C Actuarial-NAM checkout -q "$COMMIT"
python3 extract_anam_code.py Actuarial-NAM/beMTPL97.ipynb beMTPL97_code.py
echo "ANAM code ready at commit $COMMIT"
