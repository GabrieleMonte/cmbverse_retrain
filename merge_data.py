"""Merge the CLASS chunks of a dataset into one file at the network's multipoles.

Usage: python merge_data.py lcdm lcdm_test ...
Output: $CMBVERSE_WORK/datasets/<dataset>.npz with
  x (N, n_inputs), D (N, 4, n_nodes) for tt, te, ee, pp [dimensionless D_ell], derived (N, n_der)
Failed models are dropped and listed. The script stops if chunks are missing or too many failed.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import settings as st

MAX_FAILED = 1e-3  # largest acceptable fraction of failed models

# Models that pass every check in generate_data.py and are still wrong: {dataset: {row of
# settings.draw(): its inputs}}. The inputs guard against a changed draw.
#   lcdm 35: halofit is unstable there. PP at ell = 4030 is 3e-12, against 3e-21 for its neighbours,
#   and an input change of 1e-7 gives a different wrong answer. Found because two seeds of the
#   trained networks both missed it by more than a factor of 2 and no other model by 10%.
WRONG = {'lcdm': {35: [0.02707107, -4.90795133, 0.59343027, 3.33948242, 0.84613518, 0.11819915]}}
index = st.NODES - st.ells[0]


def read(path):
    with np.load(path) as d:
        return {'x': d['x'], 'D': d['D'][:, :, index], 'derived': d['derived'],
                'success': d['success'], 'attempts': d['attempts'], 'message': d['message']}


for dataset in sys.argv[1:]:
    x = st.draw(dataset)
    paths = sorted((st.WORK/'chunks'/dataset).glob('chunk_*.npz'))
    with ThreadPoolExecutor(16) as pool:
        parts = list(pool.map(read, paths))
    if not parts or sum(len(p['x']) for p in parts) != len(x):
        raise RuntimeError(f'{dataset}: {sum(len(p["x"]) for p in parts)} of {len(x)} models '
                           'present; run generate_data.py again')
    data = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if not np.array_equal(data['x'], x):
        raise RuntimeError(f'{dataset}: chunks do not match settings.draw()')

    ok = data['success']
    # The theta_s search can return -H0: the spectra are right, H0 and sigma8 are not. One model
    # in the validation part was enough to make that network useless. generate_data.py now rejects
    # these models; the ones in older chunks are dropped here.
    names = st.SCHEMES[st.split_name(dataset)[0]]['derived']
    if 'H0' in names:
        H0 = data['derived'][:, names.index('H0')]
        for i in np.where(ok & ~(H0 > 0))[0]:
            print(f'  model {i} dropped: H0 = {H0[i]:.4f} x={np.array2string(x[i], precision=4)}')
        ok = ok & (H0 > 0)
    for i, inputs in WRONG.get(dataset, {}).items():
        if not np.allclose(x[i], inputs, rtol=1e-6):
            raise RuntimeError(f'{dataset}: model {i} is not the one listed in WRONG')
        print(f'  model {i} dropped: listed as wrong x={np.array2string(x[i], precision=4)}')
        ok[i] = False
    print(f'{dataset}: {ok.sum()} good, {(~ok).sum()} failed, '
          f'{(data["attempts"] > 1).sum()} needed a retry')
    for i in np.where(data['attempts'] > 1)[0][:50]:
        print(f'  model {i} success={ok[i]} x={np.array2string(x[i], precision=4)} '
              f'{data["message"][i]}')
    if (~ok).mean() > MAX_FAILED:
        raise RuntimeError(f'{dataset}: more than {MAX_FAILED:.1%} of the models failed')

    out = st.WORK/'datasets'/f'{dataset}.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, nodes=st.NODES, row=np.where(ok)[0], x=x[ok], D=data['D'][ok],
             derived=data['derived'][ok])
    print(f'  saved {out}')
