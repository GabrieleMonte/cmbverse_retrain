#!/bin/bash
#SBATCH -J cmb_merge
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:45:00
#SBATCH -o cmb_merge.%j.out
# Merge finished datasets: sbatch jobs/merge.slurm <dataset> [<dataset> ...]
source jobs/env.sh
python3 merge_data.py "$@"
