"""Shared settings: CLASS inputs, multipole grid, and the parameter sets of every CMBverse page.

Each entry of SCHEMES defines one dataset. draw(scheme) returns the network inputs, and
class_params(scheme, row) turns one row into the full CLASS dictionary.

  lcdm      home page and Primordial Power Spectrum
  geo       Dark Energy, Curvature, Photon Optical Depth, Optical Depth and Scalar Amplitude
  matter    Dark and Baryonic Matter
  neutrino  Neutrinos (graphs 1-2), Neutrinos and Helium Fraction
  mnu       Neutrinos (mass graph); trained on the ratio to M_nu = 0

<scheme>_test holds independent models that are never trained on.
Parameter ranges and numbers of models follow the deployed emulators.
"""
import itertools
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
# Everything large goes here. On TACC the job scripts set it to a folder on $SCRATCH.
WORK = Path(os.environ.get('CMBVERSE_WORK', ROOT/'work'))

# ---- multipoles ------------------------------------------------------------
ELL_MAX = 4030  # highest multipole saved
ells = np.arange(2, ELL_MAX+1)  # every ell is saved, so the grid below can change later
SPECTRA = ['tt', 'te', 'ee', 'pp']

# Network outputs: every ell to 30, spacing 39 from 370, spacing about 40 from 2476
NODES = np.unique(np.r_[
    np.arange(2, 32), [34, 38, 42, 47, 52, 58, 64, 71, 79, 88, 98, 109, 122, 136, 152, 170, 190,
                       212, 237, 265, 296, 331],
    np.arange(370, 2477, 39), np.linspace(2476, ELL_MAX, 40).round().astype(int)])

# ---- CLASS -----------------------------------------------------------------
BASE = {
    'output': 'tCl,lCl,pCl,mPk',
    'lensing': 'yes',
    'non_linear': 'halofit',  # HMcode-2020 returns NaN at corners with Omega_Lambda = 0
    'l_max_scalars': 6000,  # above ELL_MAX: lensing mixes in power from higher ell
    # The default fast lensing jumps by up to tens of percent in TT above ell = 2500, for rounding-
    # level changes of the input, mostly at high H0
    'accurate_lensing': 1,
    'P_k_max_1/Mpc': 30.0,  # needed for halofit to converge at high ell
    'k_pivot': 0.05,  # 1/Mpc
}
ONE_MASSIVE = {'N_ur': 2.0328, 'N_ncdm': 1, 'm_ncdm': 0.06, 'T_ncdm': 0.71611}  # m_ncdm in eV
omega_rest = 6.80336e-4  # omega_gamma + omega_ur + omega_ncdm for ONE_MASSIVE

# Fiducial values of the fixed parameters
ob_fid, ocdm_fid, OL_fid = 0.02237, 0.12, 0.685
lnAs_fid, ns_fid, tau_fid = 3.044, 0.9649, 0.0544
# Neutrino pages use the Planck 2018 best fit at fixed theta_s
NU_FID = {'omega_b': 0.02238280, 'A_s': 2.100549e-9, 'n_s': 0.9660499, 'tau_reio': 0.05430842,
          '100*theta_s': 1.041783}
OCDM_NU = 0.1201075

LCDM_BOX = np.array([[0.015, 0.03], [-5.0, np.log10(0.25)], [0.0, 0.90],
                     [1.5, 4.5], [0.7, 1.3], [0.01, 0.2]])


def closure_H0(omega_m, Omega_L, Omega_k=0.0):
    """H0 [km/s/Mpc] from closure; omega_m includes photons and neutrinos."""
    return 100*np.sqrt(omega_m/(1 - Omega_L - Omega_k))


# ---------------------------------------------------------------------------
#  Parameter sets
# ---------------------------------------------------------------------------
def _lcdm():
    """300,000 uniform points plus 40,000 log-uniform in omega_cdm and 1 - Omega_Lambda."""
    lo, hi = LCDM_BOX.T
    uA = qmc.LatinHypercube(d=6, seed=2025).random(300_000)
    xA = lo + uA*(hi - lo)
    xA[:, 1] = np.log10(1e-5 + uA[:, 1]*(0.25 - 1e-5))  # uniform in omega_cdm itself

    uB = qmc.LatinHypercube(d=6, seed=2026).random(40_000)
    xB = lo + uB*(hi - lo)
    xB[:, 2] = 1 - 10**(uB[:, 2]*np.log10(1 - 0.90))
    return np.vstack([xA, xB])


def _lcdm_test():
    """64 corners, 2000 uniform points, and 2000 points with every parameter near an edge."""
    lo, hi = LCDM_BOX.T
    corners = np.array(list(itertools.product(*LCDM_BOX)))
    u = qmc.LatinHypercube(d=6, seed=777).random(4000)
    x = lo + u*(hi - lo)
    x[:2000, 1] = np.log10(1e-5 + u[:2000, 1]*(0.25 - 1e-5))
    near = np.where(u[2000:] < 0.5, 0.1*u[2000:], 1 - 0.1*(1 - u[2000:]))  # outer 5% of each axis
    x[2000:] = lo + near*(hi - lo)
    return np.vstack([corners, x])


def _geo_rows(h_de, h_k, taus):
    """Rows [Omega_Lambda, Omega_k, tau_reio, ln10^{10}A_s] of the four geometry pages."""
    om = ob_fid + ocdm_fid + omega_rest
    n = len(taus)
    de = np.column_stack([1 - om/(h_de/100)**2, 0*h_de, 0*h_de + tau_fid, 0*h_de + lnAs_fid])
    ok = np.column_stack([0*h_k + OL_fid, 1 - OL_fid - om/(h_k/100)**2, 0*h_k + tau_fid,
                          0*h_k + lnAs_fid])
    t1 = np.column_stack([np.full(n, OL_fid), np.zeros(n), taus, np.full(n, lnAs_fid)])
    t2 = t1.copy()
    t2[:, 3] = lnAs_fid + 2*(taus - tau_fid)  # holds A_s exp(-2 tau) fixed
    return np.vstack([de, ok, t1, t2])


def _geo_limits():
    om = ob_fid + ocdm_fid + omega_rest
    de = closure_H0(om, 0.0), closure_H0(om, 0.95)
    ok = closure_H0(om, OL_fid, -0.25), closure_H0(om, OL_fid, 0.25)
    return de, ok, (0.0018, 0.2)


def _geo():
    de, ok, tau = _geo_limits()
    return _geo_rows(np.linspace(*de, 15_000), np.linspace(*ok, 18_000), np.linspace(*tau, 8500))


def _geo_test():
    rng = np.random.default_rng(778)
    de, ok, tau = _geo_limits()
    return _geo_rows(rng.uniform(*de, 500), rng.uniform(*ok, 500), rng.uniform(*tau, 250))


def _matter_rows(ocdms, obs):
    """Rows [omega_b, omega_cdm, Omega_Lambda]: vary omega_cdm, then omega_b at fixed theta_s."""
    table = json.loads((ROOT/'tables'/'matter_g2_omegal.json').read_text())
    OL_spline = CubicSpline(table['omega_b'], table['Omega_Lambda'])
    g1 = np.column_stack([0*ocdms + ob_fid, ocdms, 0*ocdms + OL_fid])
    g2 = np.column_stack([obs, np.maximum(0.14237 - obs, 1e-5), OL_spline(obs)])
    return np.vstack([g1, g2])


def _matter():
    return _matter_rows(np.geomspace(1e-5, 0.25, 30_000), np.geomspace(0.005, 0.14237, 20_000))


def _matter_test():
    rng = np.random.default_rng(779)
    return _matter_rows(np.exp(rng.uniform(np.log(1e-5), np.log(0.25), 500)),
                        np.exp(rng.uniform(np.log(0.005), np.log(0.14237), 500)))


def _neutrino_rows(Neff, YHe):
    """Rows [N_ur, YHe, omega_cdm]; omega_cdm follows N_eff so that z_eq stays fixed."""
    A_eq, omega_g, A_nu = 2.93534798833e-4, 2.47297928086e-5, 8/7*(11/4)**(4/3)
    return np.column_stack([Neff, YHe, OCDM_NU + (Neff - 3.044)*omega_g/(A_nu*A_eq)])


def _neutrino():
    Neff, YHe = np.meshgrid(np.linspace(0.1, 6.9, 250), np.linspace(0.015, 0.483, 200),
                            indexing='ij')
    return _neutrino_rows(Neff.ravel(), YHe.ravel())


def _neutrino_test():
    rng = np.random.default_rng(780)
    return _neutrino_rows(rng.uniform(0.1, 6.9, 1000), rng.uniform(0.015, 0.483, 1000))


def _mnu():
    return np.linspace(0.0, 1.0, 12_000)[:, None]/3  # m_ncdm [eV]; the first row is M_nu = 0


def _mnu_test():
    rng = np.random.default_rng(781)
    return np.r_[0.0, rng.uniform(0.0, 1.0, 500)][:, None]/3


# ---------------------------------------------------------------------------
#  Row -> CLASS parameters
# ---------------------------------------------------------------------------
def _lcdm_class(row):
    omega_b, log10_ocdm, Omega_L, lnAs, n_s, tau = row
    ocdm = 10**log10_ocdm
    return {**ONE_MASSIVE, 'omega_b': omega_b, 'omega_cdm': ocdm, 'ln10^{10}A_s': lnAs,
            'n_s': n_s, 'tau_reio': tau, 'H0': closure_H0(omega_b + ocdm + omega_rest, Omega_L)}


def _geo_class(row):
    Omega_L, Omega_k, tau, lnAs = row
    H0 = closure_H0(ob_fid + ocdm_fid + omega_rest, Omega_L, Omega_k)
    return {**ONE_MASSIVE, 'omega_b': ob_fid, 'omega_cdm': ocdm_fid, 'n_s': ns_fid,
            'Omega_k': Omega_k, 'tau_reio': tau, 'ln10^{10}A_s': lnAs, 'H0': H0}


def _matter_class(row):
    omega_b, ocdm, Omega_L = row
    return {**ONE_MASSIVE, 'omega_b': omega_b, 'omega_cdm': ocdm, 'YHe': 0.245, 'n_s': ns_fid,
            'ln10^{10}A_s': lnAs_fid, 'tau_reio': tau_fid,
            'H0': closure_H0(omega_b + ocdm + omega_rest, Omega_L)}


def _neutrino_class(row):
    N_ur, YHe, ocdm = row
    return {**NU_FID, 'N_ur': N_ur, 'YHe': YHe, 'omega_cdm': ocdm}


def _mnu_class(row):
    return {**NU_FID, 'omega_cdm': OCDM_NU, 'N_ur': 0.0, 'N_ncdm': 1, 'deg_ncdm': 3.0,
            'T_ncdm': 0.71611, 'm_ncdm': row[0]}


# ---- registry --------------------------------------------------------------
# derived: order expected by the site; specs: spectra that get a network
SCHEMES = {
    'lcdm': dict(
        draw=_lcdm, test=_lcdm_test, to_class=_lcdm_class, specs=['tt', 'te', 'ee'],
        inputs=['omega_b', 'log10_omega_cdm', 'Omega_Lambda', 'ln10^{10}A_s', 'n_s', 'tau_reio'],
        derived=['z_reio', 'Omega_Lambda', 'YHe', 'A_s', 'sigma8', '100*theta_s']),
    'geo': dict(
        draw=_geo, test=_geo_test, to_class=_geo_class, specs=['tt', 'te', 'ee'],
        inputs=['Omega_Lambda', 'Omega_k', 'tau_reio', 'ln10^{10}A_s'],
        derived=['H0', 'z_reio', 'Omega_Lambda', 'YHe', 'A_s', 'sigma8', '100*theta_s']),
    'matter': dict(
        draw=_matter, test=_matter_test, to_class=_matter_class, specs=['tt', 'te', 'ee'],
        inputs=['omega_b', 'omega_cdm', 'Omega_Lambda'],
        derived=['H0', 'z_reio', 'Omega_Lambda', 'YHe', 'A_s', 'sigma8', '100*theta_s']),
    'neutrino': dict(
        draw=_neutrino, test=_neutrino_test, to_class=_neutrino_class, specs=['tt', 'te', 'ee'],
        inputs=['N_ur', 'YHe', 'omega_cdm'],
        derived=['H0', 'z_reio', 'YHe', 'A_s', 'sigma8', '100*theta_s']),
    'mnu': dict(
        draw=_mnu, test=_mnu_test, to_class=_mnu_class, specs=['tt', 'ee', 'pp'],
        inputs=['m_ncdm'],
        derived=['H0', 'z_reio', 'Omega_m', 'Omega_Lambda', 'YHe', 'A_s', 'sigma8',
                 '100*theta_s', 'Neff']),
}


def split_name(dataset):
    """'geo_test' -> ('geo', True); 'geo' -> ('geo', False)."""
    scheme = dataset.removesuffix('_test')
    if scheme not in SCHEMES:
        raise ValueError(f'unknown dataset {dataset!r}; choose from {list(SCHEMES)} (+ "_test")')
    return scheme, dataset != scheme


def draw(dataset):
    """Network inputs (N, n_inputs), in a fixed random order so partial runs stay representative."""
    scheme, is_test = split_name(dataset)
    x = SCHEMES[scheme]['test' if is_test else 'draw']()
    return x if is_test else x[np.random.default_rng(12345).permutation(len(x))]


def class_params(dataset, row):
    """Full CLASS dictionary for one row of draw(dataset)."""
    scheme, _ = split_name(dataset)
    return {**BASE, **SCHEMES[scheme]['to_class']([float(v) for v in row])}


def minutes_left(margin):
    """Minutes until this Slurm job ends, minus a margin; effectively unlimited outside a job."""
    job = os.environ.get('SLURM_JOB_ID')
    if job is None:
        return 1e9
    text = subprocess.run(['squeue', '-h', '-j', job, '-o', '%L'], capture_output=True, text=True,
                          check=True).stdout.strip()  # [days-][hours:]minutes:seconds
    days, _, clock = text.rpartition('-')
    parts = [int(v) for v in clock.split(':')]
    hours, minutes, seconds = [0]*(3 - len(parts)) + parts
    return 1440*int(days or 0) + 60*hours + minutes + seconds/60 - margin


def rank_and_size():
    """(rank, number of tasks, rank on this node) from the job launcher; (0, 1, 0) alone."""
    sets = [('PMI_RANK', 'PMI_SIZE', 'MPI_LOCALRANKID'),
            ('OMPI_COMM_WORLD_RANK', 'OMPI_COMM_WORLD_SIZE', 'OMPI_COMM_WORLD_LOCAL_RANK'),
            ('MV2_COMM_WORLD_RANK', 'MV2_COMM_WORLD_SIZE', 'MV2_COMM_WORLD_LOCAL_RANK')]
    if 'SLURM_STEP_ID' in os.environ:
        sets.append(('SLURM_PROCID', 'SLURM_STEP_NUM_TASKS', 'SLURM_LOCALID'))
    for rank, size, local in sets:
        if rank in os.environ and size in os.environ:
            r = int(os.environ[rank])
            return r, int(os.environ[size]), int(os.environ.get(local, r))
    return 0, 1, 0
