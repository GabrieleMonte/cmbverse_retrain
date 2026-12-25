"""Pilot CLASS training set for the retrained CMBverse LCDM emulators.

Workflow
  1. Draw the 64 corners of the parameter box plus a seeded Latin hypercube.
  2. Run vanilla CLASS v3.3.4 with non-linear lensing for each model.
  3. Check every spectrum, rerun failed ones, and record what happened.
  4. Checkpoint in small chunks (rerunning the script resumes) and merge at the end.

Output: data/pilot_lcdm_seed{SEED}_v0.npz
  x        (N, 6)        omega_b, log10(omega_cdm), Omega_Lambda, ln10^{10}A_s, n_s, tau_reio
  D        (N, 4, n_ell) D_ell = ell(ell+1)C_ell/2pi for tt, te, ee, pp [dimensionless], every ell
  derived  (N, 6)        H0 [km/s/Mpc], z_reio, YHe, A_s, sigma8, 100*theta_s
  is_corner, success, attempts, time_s, message   per-model diagnostics
Failed models are stored as NaN with success = False.
"""
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

N_THREADS = 3  # OpenMP threads per CLASS process
os.environ['OMP_NUM_THREADS'] = str(N_THREADS)  # must be set before classy is imported

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'class_vanilla'))

# ---- configuration ---------------------------------------------------------
SEED = 20261225
N_LHC = 1936  # Latin-hypercube models, on top of the 64 corners
CHUNK = 20  # models per checkpoint file
N_WORKERS = 3
MAX_ATTEMPTS = 3
ELL_MAX = 4030  # highest multipole saved; CLASS computes up to l_max_scalars

NAMES = ['omega_b', 'log10_omega_cdm', 'Omega_Lambda', 'ln10^{10}A_s', 'n_s', 'tau_reio']
BOX = np.array([[0.015, 0.03], [-5.0, -0.60206], [0.0, 0.90],
                [1.5, 4.5], [0.7, 1.3], [0.01, 0.2]])
SPECTRA = ['tt', 'te', 'ee', 'pp']
DERIVED = ['z_reio', 'YHe', 'A_s', 'sigma8', '100*theta_s']

# omega_gamma + omega_ur + omega_ncdm for the neutrino settings below
omega_rest = 6.80336e-4

BASE = {
    'output': 'tCl,lCl,pCl,mPk',
    'lensing': 'yes',
    'non_linear': 'halofit',
    'l_max_scalars': 6000,  # above ELL_MAX: lensing mixes in power from higher ell
    'P_k_max_1/Mpc': 30.0,  # needed for halofit to converge at high ell
    'k_pivot': 0.05,  # 1/Mpc
    # Neutrinos: one massive (0.06 eV) and the rest massless
    'N_ur': 2.0328,
    'N_ncdm': 1,
    'm_ncdm': 0.06,  # eV
    'T_ncdm': 0.71611,
}

ells = np.arange(2, ELL_MAX+1)
CHUNK_DIR = ROOT/'data'/f'chunks_lcdm_seed{SEED}_v0'
OUT = ROOT/'data'/f'pilot_lcdm_seed{SEED}_v0.npz'


# ---- sampling --------------------------------------------------------------
def draw_models():
    """Corners of BOX first, then the Latin hypercube. Returns (x, is_corner)."""
    corners = np.array(list(itertools.product(*BOX)))
    unit = qmc.LatinHypercube(d=len(BOX), seed=SEED).random(N_LHC)
    lhc = qmc.scale(unit, BOX[:, 0], BOX[:, 1])
    is_corner = np.r_[np.ones(len(corners), bool), np.zeros(N_LHC, bool)]
    return np.vstack([corners, lhc]), is_corner


def H0_from_OL(omega_b, omega_cdm, Omega_L):
    """H0 [km/s/Mpc] that closes a flat universe."""
    return 100*np.sqrt((omega_b + omega_cdm + omega_rest)/(1 - Omega_L))


# ---- CLASS -----------------------------------------------------------------
def check_spectra(D, z_reio):
    """Return '' if the spectra are physical, otherwise the reason they are not."""
    if not np.isfinite(D).all():
        return 'non-finite spectrum'
    if (D[0] <= 0).any() or (D[2] <= 0).any() or (D[3] <= 0).any():
        return 'non-positive TT, EE or PP'
    if (np.abs(D[1]) > np.sqrt(D[0]*D[2])).any():
        return '|TE| > sqrt(TT*EE)'
    if not z_reio > 0.5:  # CLASS occasionally returns a model without reionisation (z_reio = 0)
        return f'no reionisation: z_reio = {z_reio}'
    return ''


def run_class(p):
    """One CLASS run. Returns (D, derived); raises if CLASS fails."""
    from classy import Class

    omega_b, log10_ocdm, Omega_L, lnAs, n_s, tau = [float(v) for v in p]
    H0 = H0_from_OL(omega_b, 10**log10_ocdm, Omega_L)
    cosmo = Class()
    try:
        cosmo.set(BASE)
        cosmo.set({'omega_b': omega_b, 'omega_cdm': 10**log10_ocdm, 'H0': H0,
                   'ln10^{10}A_s': lnAs, 'n_s': n_s, 'tau_reio': tau})
        cosmo.compute()
        cls = cosmo.lensed_cl(ELL_MAX)
        D = np.array([cls[s][ells] for s in SPECTRA])*ells*(ells+1)/(2*np.pi)
        der = cosmo.get_current_derived_parameters(DERIVED)
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()
    return D, np.array([H0] + [der[name] for name in DERIVED])


def run_model(p):
    """Run one model with checks and retries. Returns a dict with fixed keys."""
    t0 = time.time()
    messages = []
    for attempt in range(1, MAX_ATTEMPTS+1):
        try:
            D, der = run_class(p)
            problem = check_spectra(D, der[1])
        except Exception as err:  # per-model boundary: record it and carry on
            problem = f'CLASS error: {str(err)[-300:]}'
        if not problem:
            break
        messages.append(f'attempt {attempt}: {problem}')

    success = not problem
    if not success:
        D = np.full((len(SPECTRA), len(ells)), np.nan)
        der = np.full(1 + len(DERIVED), np.nan)
    return {'D': D.astype(np.float32), 'derived': der, 'success': success,
            'attempts': attempt, 'time_s': time.time() - t0, 'message': ' | '.join(messages)}


def run_chunk(k, x):
    """Run and save chunk k. The file only appears once the chunk is complete."""
    rows = [run_model(p) for p in x]
    data = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    tmp = CHUNK_DIR/f'tmp_{k:04d}.npz'
    np.savez(tmp, x=x, **data)
    tmp.rename(CHUNK_DIR/f'chunk_{k:04d}.npz')
    return k, int((~data['success']).sum()), int((data['attempts'] > 1).sum())


# ---- run -------------------------------------------------------------------
x, is_corner = draw_models()
chunks = [x[i:i+CHUNK] for i in range(0, len(x), CHUNK)]
CHUNK_DIR.mkdir(parents=True, exist_ok=True)
todo = [k for k in range(len(chunks)) if not (CHUNK_DIR/f'chunk_{k:04d}.npz').exists()]
print(f'{len(x)} models in {len(chunks)} chunks, {len(todo)} chunks to run', flush=True)

t0 = time.time()
with ProcessPoolExecutor(N_WORKERS, mp_context=get_context('fork')) as pool:
    jobs = [pool.submit(run_chunk, k, chunks[k]) for k in todo]
    for i, job in enumerate(as_completed(jobs), start=1):
        k, n_failed, n_retried = job.result()
        left = (time.time() - t0)/i*(len(todo) - i)/60
        print(f'  chunk {k:>4d}  [{i}/{len(todo)}]  failed={n_failed}  retried={n_retried}  '
              f'about {left:.0f} min left', flush=True)

# ---- merge -----------------------------------------------------------------
parts = [dict(np.load(CHUNK_DIR/f'chunk_{k:04d}.npz')) for k in range(len(chunks))]
merged = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
if not np.array_equal(merged['x'], x):
    raise RuntimeError(f'chunks in {CHUNK_DIR} come from a different configuration')
np.savez(OUT, ells=ells, names=NAMES, spectra=SPECTRA, derived_names=['H0'] + DERIVED,
         is_corner=is_corner, **merged)

bad = np.where(~merged['success'])[0]
print(f'saved {OUT.name}: {len(x) - len(bad)} good, {len(bad)} failed, '
      f'{(merged["attempts"] > 1).sum()} needed a retry')
for i in bad:
    print(f'  FAILED model {i} (corner={is_corner[i]}): {merged["message"][i]}')
