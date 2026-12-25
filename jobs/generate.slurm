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
export IBRUN_QUIET=1
for dataset in "$@"; do
    ibrun python generate_data.py $dataset || exit 1
done
