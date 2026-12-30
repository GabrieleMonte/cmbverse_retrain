# CMBverse emulators: data generation and training

Retrains every CMBverse network from new CLASS spectra. Each network is 6 x 512 with the Alsing
activation, as in CONNECT (Nygaard et al., arXiv:2205.15726).

## What changed from the deployed networks

| | Deployed | Here |
|---|---|---|
| Lensing | linear, `l_max_scalars = 4030` | halofit, `l_max_scalars = 6000`, `P_k_max = 30/Mpc` |
| Lensing method | CLASS default (fast) | `accurate_lensing = 1` |
| Multipoles | 115 or 123, spacing 100 above 2500 | 146, spacing 40 above 2476, every ell to 31 |
| Failed CLASS runs | went into the training set | detected and rerun, up to 3 times |
| Split | corners mostly never trained on | fixed random 80/10/10 |
| Optimizer | AMSGrad, epsilon = 1e-4, max-norm 5 | Adam, epsilon = 1e-7, no max-norm |
| Learning rate | constant 1e-4 | 1e-4, 1e-5, 1e-6 |
| Stop | fixed number of epochs | smoothed validation loss gains < 3% in 1000 epochs |
| Kept epoch | lowest training loss | lowest validation loss |
| Derived parameters | extra outputs of the TT network | own network, joined to TT at export |
| Fixed derived parameters | outputs of the network | returned as the constant (relative spread below 1e-5) |
| Arithmetic | not recorded | full single precision: TensorFloat-32, the A100 default, is turned off |
| Seeds, home page | one per spectrum | three per spectrum, lowest validation loss exported |

Unchanged: parameter ranges, number of models, network size, loss, batch size, gradient clipping.

## Steps on TACC (Lonestar6)

Run everything from this folder. If you have several allocations, add `-A <project>` to `sbatch`.

**1. Set up** (once)

The jobs use the CLASS and TensorFlow 2.13.1 already in `~/.local` for Python 3.9, with two additions:

    mkdir class_vanilla
    ln -s $WORK/class_default/python/build/lib.linux-x86_64-cpython-39/classy_default.cpython-39-x86_64-linux-gnu.so \
        class_vanilla/classy.cpython-39-x86_64-linux-gnu.so
    module load python3
    python3 -m pip install --no-deps --no-cache-dir --target $WORK/cmbverse_cudnn nvidia-cudnn-cu11==8.6.0.163

The link makes `import classy` load unmodified CLASS v3.3.0; the `classy` in `~/.local` is the
`class_fDE` build. TensorFlow 2.13 needs cuDNN 8.6 or newer: TACC's module is 8.2 and the copy in
`~/.local` is incomplete. Then check on a GPU node:

    sbatch -p gpu-a100-dev -N 1 -n 1 -t 00:15:00 --wrap "source jobs/env.sh; python3 check_install.py"

It must end with `3 GPU`, `GPU compilation: ok, True` and `installation ok` (it did on 2026-12-25;
the `AtomicFunction.__del__` message after it is harmless). All results go to `$SCRATCH/cmbverse`,
which can be changed in `jobs/env.sh`. TACC deletes old files on `$SCRATCH`, so copy the results you
want to keep.

`bash jobs/setup.sh` instead builds a separate environment in `$WORK/cmbverse_env` (TensorFlow
2.15.1, classy 3.3.4.0), which the jobs use if it exists. It has not been run on TACC.

**2. Test the CLASS job on one node**

    sbatch -N 1 -n 1 jobs/generate.slurm lcdm_test

Look at `cmb_class.<job>.out`: it prints seconds per model and the time left. Each CLASS run needs
4.0 GB, so a node runs 32 at once with 4 threads each (`CLASS_THREADS` in `jobs/generate.slurm`),
not 128. The node-hours for `lcdm` are `340000 * (s/model) / 32 / 3600`. Measured: 6.4 s/model,
4,064 models in 13.8 minutes, so about 19 node-hours for `lcdm` and 28 for all datasets.

**3. Generate all spectra**

    sbatch jobs/generate.slurm lcdm
    sbatch jobs/generate.slurm geo matter neutrino mnu geo_test matter_test neutrino_test mnu_test

Submit the same line again until every task prints `COMPLETE`.

**4. Merge**

    sbatch jobs/merge.slurm lcdm geo matter neutrino mnu lcdm_test geo_test matter_test neutrino_test mnu_test

This lists every model that needed a retry, and stops if any are missing.

**5. Two-hour training test**

    sbatch -p gpu-a100-dev -N 2 -n 6 -t 02:00:00 jobs/train.slurm jobs/tasks_test.txt

Compare `val` for Adam and AMSGrad at the same epoch in `$SCRATCH/cmbverse/logs/`. The logs also give
seconds per epoch. If Adam is worse, add `--optimizer amsgrad` to the lines of `tasks_all.txt`.

Result: Adam was better in all three. Final validation loss for TT, TE, EE: 2.2e-4, 6.4e-4, 2.1e-4
with Adam and 6.8e-4, 1.4e-3, 1.1e-3 with AMSGrad, so `tasks_all.txt` was left as it is. One epoch
of an `lcdm` network takes 0.25 s on one A100 in the default reduced precision.

**6. Train everything**

    sbatch jobs/train.slurm jobs/tasks_all.txt

Submit again if the job ends before every network is `DONE`. Finished networks are skipped and the
others continue where they stopped. All 26 networks took 2 hours 8 minutes on 2 nodes (724
GPU-minutes); the longest single network (`lcdm te`, seed 3) took 80 minutes. One epoch of an `lcdm`
network takes 0.40 s.
The step 5 test and a first training of all networks (Dec 28-29, 2026) ran in the GPU's default
reduced precision, where an epoch is faster. All networks were then retrained from scratch in full
precision (Dec 29); the times in this step and the accuracy numbers under "Known limits" are from
that retraining.

**7. Evaluate and export** (after `source jobs/env.sh`)

    python3 evaluate.py
    python3 export.py

Both finish in under a minute without a GPU. On a login node, which allows few threads, first run
`export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 CUDA_VISIBLE_DEVICES=`.

`evaluate.py` compares each network with independent CLASS runs, with the 64 corners reported
separately. `export.py` writes the models for the website, and the multipoles and output slices that
its modules need.

**8. Convert for the website** (on any machine, in a separate environment with these exact versions)

The models of the full-precision retraining (Dec 29, 2026) are in `export/` of this repository, as
`export.py` wrote them: 15 SavedModels and five meta files, 100 MB. This step can therefore start
from a clone, with no access to TACC. The home page uses seed 3 for TT and seed 1 for TE and EE.

    python3 -m venv ~/tfjs-convert-env && source ~/tfjs-convert-env/bin/activate
    pip install "setuptools<81" tensorflow==2.15.1 tensorflow-decision-forests==1.8.1 \
        tensorflowjs==4.15.0 jax==0.4.20 jaxlib==0.4.20
    tensorflowjs_converter --input_format=tf_saved_model --output_format=tfjs_graph_model \
        export/lcdm_tt CMBverse/emulator/<new folder>

Repeat for each folder in `export/`. Each `emulator/cmb-emulator-*.js` module on the site then needs
the `ell` list and `perModel` slices from `<scheme>_meta.json`, and each page the new model paths.
The stored reference curves in `emulator/data/` use linear lensing, so they must be remade with the
CLASS settings in `settings.py`. Inputs and derived parameters keep their present order:

| Dataset | Site module | Models it replaces |
|---|---|---|
| `lcdm` | `cmb-emulator-separate.js` | `sep_{tt,te,ee}_5000ep` |
| `geo` | `cmb-emulator-geo.js` | `sep_{tt,te,ee}_curv` |
| `matter` | `cmb-emulator-matter.js` | `sep_{tt,te,ee}_matter` |
| `neutrino` | `cmb-emulator-neutrino.js` | `sep_{tt,te,ee}_neutrino` |
| `mnu` | `cmb-emulator-mnu.js` | `sep_{tt,ee,pp}_mnu_reparam` |

## Files

| File | Purpose |
|---|---|
| `settings.py` | CLASS settings, multipoles, and the parameter set of every page |
| `generate_data.py`, `merge_data.py` | CLASS runs and the training files |
| `emulator.py`, `train.py`, `run_queue.py` | the network, its training, and the multi-GPU queue |
| `evaluate.py`, `export.py` | accuracy tests and website models |
| `check_install.py` | compares CLASS with reference spectra and tests the GPU |
| `generate_pilot.py`, `check_pilot.py` | the 2,000-model pilot (Mac) |

## Known limits

- With these settings CLASS agrees with a more precise run (`l_max_scalars = 8000`) to 0.3% or better
  in TT and EE at the nine models tested, including H0 = 130-168 and three box corners. With the
  default fast lensing, TT was off by up to 29% above ell = 2500 at H0 = 130.
- A smaller jump remains: rounding-level changes of the input can move EE by about 0.12% and TT by
  0.04% (largest near ell = 800-1000 in EE). This is a few percent of cosmic variance.
- The 2,000-model pilot was run before `accurate_lensing` was added.
- The home-page TE network is fitted to TE itself, not to a logarithm, so models with a small
  amplitude are fitted less well. As a fraction of the model's own largest |TE|, the largest error
  is 0.06% (median) and 0.6% (worst) for uniform test models, and 1.1% and 16% at the 64 corners.
  361 of the 4,064 test models, 320 of them with ln(10^10 A_s) below 1.65, are off by more than
  five cosmic variances at some multipole.
- In the `lcdm` derived parameters, the percent error of Omega_Lambda is meaningless near
  Omega_Lambda = 0; the median error is 0.004%.
- The `mnu` derived parameters are fitted less closely than the data allow: sigma8 is off by 0.02%
  (median) and 0.27% (worst, at M_nu = 0), while the CLASS values scatter by less than 0.001%.
  That set has 9,599 training models, so an epoch is 18 steps against 78 or more elsewhere.
- One `lcdm` model passed every check in `generate_data.py` and is still wrong: row 35 of the draw,
  inputs [0.0271, -4.908, 0.5934, 3.3395, 0.8461, 0.1182]. Halofit is unstable there (PP at
  ell = 4030 is 3e-12, against 3e-21 for its neighbours; an input change of 1e-7 gives a different
  wrong answer). `merge_data.py` drops it by name (`WRONG`). CLASS is not reliable near that point
  (log10 omega_cdm below about -4.8), whatever the networks return there.
- A second, milder model of the same kind was found after the retraining and is still in
  `lcdm.npz`: row 282070 of the draw (row 282053 of the file), inputs [0.0248, -4.952, 0.6716,
  3.7473, 1.1227, 0.1140]. Its TT is 9% off above ell = 3900 and PP at ell = 4030 is 2e-16; an
  input change of 1e-7 changes TT by a factor of 16. It is in the validation part, so no network
  was fitted to it, but it carries 62% and 70% of the validation loss logged for the home-page TT
  and TE networks: without it these are 8.1e-6 and 1.9e-4, close to the test losses 7.7e-6 and
  1.3e-4. The chosen seeds are the same with or without it, and the kept weights beat the
  last-epoch weights on the test part in all nine networks. Add it to `WRONG` before training
  again; removing a model changes the whole split.
- Apart from that model, no `lcdm` training model is missed by the retrained networks by more than
  1.1% in TT or 3.1% in EE above ell = 30, and no model of the other training sets or of any test
  set has a lensing tail out of line with its neighbours.
- TE is trained on absolute values, so it is less accurate for small A_s.
- The B-mode table on the tensor page is not made here. It uses HMcode-2020, not halofit. HMcode
  cannot be used for the training set: it returned NaN at 9 of the 44 box corners tested, all with
  Omega_Lambda = 0. Halofit worked at all 64.
