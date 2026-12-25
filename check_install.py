"""Check the installation: CLASS against stored spectra from another machine, and the GPU.

Usage: python check_install.py            compare with tables/reference.npz
       python check_install.py --write    write that file (done once, on the Mac)
"""
import os
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np

import generate_data as gen
import settings as st

# Rounding differences between machines alone can move EE by about 0.12% (see README)
MAX_DIFF = 0.2  # % allowed on D_ell up to ell = 2500
REFERENCE = st.ROOT/'tables'/'reference.npz'

current = {}
for scheme in st.SCHEMES:
    row = st.draw(f'{scheme}_test')[-1]
    result = gen.run_model(f'{scheme}_test', row)
    if not result['success']:
        raise RuntimeError(f'{scheme}: CLASS failed: {result["message"]}')
    current[scheme] = result['D'][:, st.NODES - 2]
    print(f'CLASS {scheme}: ok, {result["time_s"]:.1f} s')

if '--write' in sys.argv:
    np.savez(REFERENCE, **current)
    print(f'saved {REFERENCE}')
    sys.exit()

ref = np.load(REFERENCE)
for scheme, D in current.items():
    size = ref[scheme].copy()
    size[1] = np.sqrt(size[0]*size[2])  # TE relative to sqrt(TT*EE)
    diff = 100*np.abs(D - ref[scheme])/size
    low, high = diff[:, st.NODES <= 2500].max(), diff[:, st.NODES > 2500].max()
    print(f'{scheme}: largest difference from the reference {low:.4f}% to ell = 2500, '
          f'{high:.4f}% above')
    if low > MAX_DIFF:
        raise RuntimeError(f'{scheme}: CLASS differs from the reference by {low:.3f}%')

import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
print(f'TensorFlow {tf.__version__}, {len(gpus)} GPU')
if gpus:
    f = tf.function(lambda a: tf.reduce_sum(tf.matmul(a, a)), jit_compile=True)
    print('GPU compilation: ok,', float(f(tf.ones((1000, 1000)))) == 1e9)
else:
    print('No GPU here: run this once on a GPU node before training')
print('installation ok')
