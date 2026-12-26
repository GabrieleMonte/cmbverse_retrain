#!/bin/bash
#SBATCH -J cmb_train
#SBATCH -p gpu-a100
#SBATCH -N 4
#SBATCH -n 12
#SBATCH -t 24:00:00
#SBATCH -o cmb_train.%j.out
# Training: sbatch jobs/train.slurm jobs/tasks_all.txt
# One task per GPU (-n = 3 x -N). Submit again to continue.
source jobs/env.sh
export GPUS_PER_NODE=3
ibrun python3 run_queue.py ${1:-jobs/tasks_all.txt}
