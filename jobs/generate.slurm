#!/bin/bash
#SBATCH -J cmb_class
#SBATCH -p development
#SBATCH -N 8
#SBATCH -n 8
#SBATCH -t 02:00:00
#SBATCH -o cmb_class.%j.out
# CLASS runs: sbatch jobs/generate.slurm <dataset> [<dataset> ...]
# One task per node (-n must equal -N); each uses all cores. Submit again to continue.
source jobs/env.sh
# Each CLASS run peaks at 4.0 GB (accurate lensing to ell = 6000), so 128 runs at once exceed the
# 256 GB of a node. 32 runs x 4 threads use all 128 cores and about 130 GB.
export CLASS_THREADS=4
export IBRUN_QUIET=1
for dataset in "$@"; do
    ibrun python3 generate_data.py $dataset || exit 1
done
