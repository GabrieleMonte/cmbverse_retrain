"""Check the pilot set: failures, retries, and the interpolation error of candidate ell grids.

The site interpolates the network nodes with a natural cubic spline in D_ell, so each grid is
tested by splining the exact CLASS values at its nodes and comparing with every ell.
Errors are the largest in each ell band [%], relative to D_ell (TT, EE) or sqrt(TT*EE) (TE).
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

# ---- configuration ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
IN = ROOT/'data'/'pilot_lcdm_seed20261225_v0.npz'
ELL_SWITCH = 2476  # last node of the present grid before its spacing goes to 100
SPACINGS = [100, 60, 50, 40, 30]
BANDS = [(2, 30), (31, 2476), (2477, 4030)]

# Present grid below ELL_SWITCH
LOW = np.r_[np.arange(2, 18), [19, 21, 23, 25, 28, 31, 34, 38, 42, 47, 52, 58, 64, 71, 79, 88,
            98, 109, 122, 136, 152, 170, 190, 212, 237, 265, 296, 331],
            np.arange(370, ELL_SWITCH+1, 39)]


def make_grid(spacing):
    """Present grid up to ELL_SWITCH, then about `spacing` up to 4030."""
    if spacing == 100:
        return np.r_[LOW, np.arange(2530, 4031, 100)]
    n = int(np.ceil((4030 - ELL_SWITCH)/spacing))
    return np.r_[LOW, np.linspace(ELL_SWITCH, 4030, n+1).round().astype(int)[1:]]


# ---- failures --------------------------------------------------------------
d = np.load(IN)
ok = d['success']
ells = d['ells']
print(f'{len(ok)} models: {(~ok).sum()} failed ({(~ok & d["is_corner"]).sum()} corners), '
      f'{(d["attempts"] > 1).sum()} retried, median {np.median(d["time_s"]):.1f} s per model')
for i in np.where(d['attempts'] > 1)[0]:
    print(f'  model {i}: success={ok[i]}  {d["message"][i]}')

# ---- ell grids -------------------------------------------------------------
D = d['D'][ok].astype(float)
norm = {'tt': D[:, 0], 'te': np.sqrt(D[:, 0]*D[:, 2]), 'ee': D[:, 2]}
for spacing in SPACINGS:
    grid = make_grid(spacing)
    print(f'\nspacing {spacing} above ell = {ELL_SWITCH}: {len(grid)} nodes  '
          '(median | 95% | worst model)')
    for j, s in enumerate(['tt', 'te', 'ee']):
        spline = CubicSpline(grid, D[:, j][:, grid - ells[0]], axis=1, bc_type='natural')
        err = 100*np.abs(spline(ells) - D[:, j])/norm[s]
        cells = []
        for lo, hi in BANDS:
            worst = err[:, (ells >= lo) & (ells <= hi)].max(axis=1)
            cells.append(f'{lo}-{hi}: {np.median(worst):.3f} | {np.percentile(worst, 95):.3f}'
                         f' | {worst.max():.3f}')
        print(f'  {s}  ' + '    '.join(cells))
