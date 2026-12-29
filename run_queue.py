"""Train a list of networks on all GPUs of a job: ibrun python run_queue.py jobs/tasks_all.txt

Start one task per GPU. Each task takes the next free line of the list, trains it with train.py, and
moves on. Finished networks are skipped, so submitting the same job again continues the list.
Logs: $CMBVERSE_WORK/logs/<line>.log
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import settings as st

GPUS_PER_NODE = int(os.environ.get('GPUS_PER_NODE', 3))
MARGIN = 5  # minutes kept free at the end of a job
MIN_START = 10  # do not start a network with less than this many minutes left

job = os.environ.get('SLURM_JOB_ID', f'local{os.getppid()}')
rank, size, local = st.rank_and_size()
tasks = [line.split('#')[0].split() for line in Path(sys.argv[1]).read_text().splitlines()]
tasks = [t for t in tasks if t]
log_dir, lock_dir = st.WORK/'logs', st.WORK/'locks'
log_dir.mkdir(parents=True, exist_ok=True)
lock_dir.mkdir(parents=True, exist_ok=True)


dead = set()  # jobs known to have ended


def is_running(owner):
    """Whether another job is still in the queue."""
    if owner in dead:
        return False
    out = subprocess.run(['squeue', '-h', '-j', owner], capture_output=True, text=True)
    if not out.stdout.strip():
        dead.add(owner)
    return owner not in dead


def others(name):
    """Running jobs, other than this one, that hold a lock on a network."""
    found = []
    for lock in lock_dir.glob(f'{name}.*.lock'):
        owner = lock.name[len(name) + 1:-len('.lock')]
        if owner != job and not owner.startswith('local') and is_running(owner):
            found.append(owner)
    return found


def claim(name):
    """Claim a network for this job; False if this or another running job already has it.

    The lock is the file <name>.<job>.lock. Creating it is atomic, so one task of a job gets it,
    and locks of ended jobs are ignored and never renamed. (Before, one lock file per network was
    written after it was created and renamed when stale; tasks that read it in between both
    claimed the network.) Two jobs that start a network at the same instant both leave it.
    """
    if others(name):
        return False
    lock = lock_dir/f'{name}.{job}.lock'
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        return False
    if others(name):  # each job looks after making its lock, so at least one sees the other
        lock.unlink()
        return False
    return True


time.sleep(0.2*rank)  # avoids all tasks reading the locks at the same instant
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(local % GPUS_PER_NODE)}
for key in list(env):  # train.py is a plain process, not an MPI task
    if key.startswith(('PMI_', 'OMPI_', 'MV2_')):
        del env[key]
n_failed = 0
for task in tasks:
    name = '_'.join(task).replace('--', '')
    left = st.minutes_left(MARGIN)
    if left < MIN_START:
        break
    if not claim(name):
        continue
    print(f'[{rank}/{size}] GPU {env["CUDA_VISIBLE_DEVICES"]}: {" ".join(task)}', flush=True)
    with open(log_dir/f'{name}.log', 'a') as log:
        code = subprocess.run([sys.executable, str(st.ROOT/'train.py'), *task,
                               '--minutes', f'{left:.1f}'], env=env, stdout=log, stderr=log)
    last = (log_dir/f'{name}.log').read_text().splitlines()[-1][:200]
    n_failed += code.returncode != 0
    print(f'[{rank}] {"FAILED" if code.returncode else "ok"}: {last}', flush=True)
print(f'[{rank}] no more work for this task; {n_failed} failed', flush=True)
