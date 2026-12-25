#!/bin/bash
# One-time installation. Run inside an idev session: bash jobs/setup.sh
set -e
source jobs/env.sh
python3 -c "import sys; v = sys.version_info[:2]; assert (3, 9) <= v <= (3, 11), \
f'Python {v} found; TensorFlow 2.15 needs 3.9-3.11: load another python3 module in jobs/env.sh'"
python3 -m venv $CMBVERSE_ENV
source jobs/env.sh
pip install --upgrade pip
pip install "tensorflow[and-cuda]==2.15.1" "scipy<1.14"
CC=gcc pip install --no-cache-dir "classy==3.3.4.0"
python check_install.py
