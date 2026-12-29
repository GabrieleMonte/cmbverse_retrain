"""Run CLASS for one dataset, on one or many nodes, with checks, retries and checkpoints.

Usage
  python generate_data.py lcdm                      one node
  ibrun -n $NODES python generate_data.py lcdm      one task per node, all cores of each node
Options: --minutes M (stop cleanly after M minutes; default: shortly before the job ends),
--workers W, --limit N (first N models only).

Rerunning continues where the last run stopped. Output: $CMBVERSE_WORK/chunks/<dataset>/*.npz
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

# One thread per CLASS run is most efficient, but each run needs 4.0 GB: raise CLASS_THREADS when
# cores x 4 GB is more than the memory of the node (jobs/generate.slurm does)
N_THREADS = int(os.environ.get('CLASS_THREADS', 1))
os.environ['OMP_NUM_THREADS'] = str(N_THREADS)  # must be set before classy is imported

import numpy as np

import settings as st

if (st.ROOT/'class_vanilla').exists():  # local Mac build; TACC uses the installed classy
    sys.path.insert(0, str(st.ROOT/'class_vanilla'))

# ---- configuration ---------------------------------------------------------
CHUNK = 10  # models per checkpoint file
MAX_ATTEMPTS = 3
MARGIN = 10  # minutes kept free at the end of a job, so running chunks can finish
MAX_CRASHES = 5  # times the worker pool is rebuilt after a hard CLASS crash
THETA_TOL = 5e-6  # allowed |100*theta_s - target|; the normal scatter is about 7e-7


# ---- one model -------------------------------------------------------------
def check_model(D, der, params):
    """Return '' if the result is physical, otherwise the reason it is not."""
    if not np.isfinite(D).all():
        return 'non-finite spectrum'
    if (D[0] <= 0).any() or (D[2] <= 0).any() or (D[3] <= 0).any():
        return 'non-positive TT, EE or PP'
    if (np.abs(D[1]) > np.sqrt(D[0]*D[2])).any():
        return '|TE| > sqrt(TT*EE)'
    if not der['z_reio'] > 0:  # CLASS occasionally returns a model without reionisation
        return f'no reionisation: z_reio = {der["z_reio"]}'
    if not der.get('H0', 1) > 0:  # the theta_s search can return -H0; sigma8 is then wrong too
        return f'unphysical H0 = {der["H0"]}'
    target = params.get('100*theta_s')
    if target is not None and abs(der['100*theta_s'] - target) > THETA_TOL:
        return f'100*theta_s = {der["100*theta_s"]} missed its target {target}'
    return ''


def run_class(params, names):
    """One CLASS run. Returns (D, derived dict); raises if CLASS fails."""
    from classy import Class

    cosmo = Class()
    try:
        cosmo.set(params)
        cosmo.compute()
        cls = cosmo.lensed_cl(st.ELL_MAX)
        D = np.array([cls[s][st.ells] for s in st.SPECTRA])*st.ells*(st.ells+1)/(2*np.pi)
        der = cosmo.get_current_derived_parameters(names)
    finally:
        cosmo.struct_cleanup()
        cosmo.empty()
    return D, der


def run_class_isolated(params, names):
    """run_class in a child process, so that a hard CLASS crash fails one model and not the job.

    One neutrino model in 50,000 gave a segmentation fault that a change of 1e-6 in N_ur removed.
    """
    recv, send = get_context('fork').Pipe(duplex=False)

    def child():
        try:
            send.send((True, run_class(params, names)))
        except Exception as err:  # reported to the parent, which raises it again
            send.send((False, str(err)))

    process = get_context('fork').Process(target=child)
    process.start()
    send.close()  # the parent's copy, so that recv() ends if the child dies
    try:
        ok, result = recv.recv()
    except EOFError:
        process.join()
        raise RuntimeError(f'CLASS crashed hard (exit code {process.exitcode})') from None
    finally:
        recv.close()
    process.join()
    if not ok:
        raise RuntimeError(result)
    return result


def run_model(dataset, row):
    """Run one model with checks and retries. Returns a dict with fixed keys."""
    names = st.SCHEMES[st.split_name(dataset)[0]]['derived']
    params = st.class_params(dataset, row)
    t0 = time.time()
    messages = []
    for attempt in range(1, MAX_ATTEMPTS+1):
        try:
            D, der = run_class_isolated(params, names)
            problem = check_model(D, der, params)
        except Exception as err:  # per-model boundary: record it and carry on
            problem = f'CLASS error: {str(err)[-300:]}'
        if not problem:
            break
        messages.append(f'attempt {attempt}: {problem}')

    if problem:
        D = np.full((len(st.SPECTRA), len(st.ells)), np.nan)
        der = dict.fromkeys(names, np.nan)
    return {'D': D.astype(np.float32), 'derived': np.array([der[n] for n in names]),
            'success': not problem, 'attempts': attempt, 'time_s': time.time() - t0,
            'message': ' | '.join(messages)}


def run_chunk(dataset, k, x, out_dir, deadline):
    """Run and save chunk k; None if the deadline has passed. Files only appear once complete."""
    if time.time() > deadline:
        return None
    rows = [run_model(dataset, row) for row in x]
    data = {key: np.array([row[key] for row in rows]) for key in rows[0]}
    tmp = out_dir/f'tmp_{k:05d}_{os.getpid()}.npz'
    np.savez(tmp, x=x, **data)
    tmp.rename(out_dir/f'chunk_{k:05d}.npz')
    n_failed, n_retried = int((~data['success']).sum()), int((data['attempts'] > 1).sum())
    return k, n_failed, n_retried, data['time_s'].mean()


# ---- driver ----------------------------------------------------------------
def available_cores():
    """Cores this task may use, after undoing any single-core binding by the MPI launcher."""
    if not hasattr(os, 'sched_setaffinity'):
        return os.cpu_count()
    try:
        os.sched_setaffinity(0, range(os.cpu_count()))
    except OSError:
        pass  # the scheduler limits this job to part of the node
    return len(os.sched_getaffinity(0))


def lock_settings(dataset, out_dir):
    """Refuse to mix chunks that were made with different CLASS settings."""
    info = json.dumps({'BASE': st.BASE, 'chunk': CHUNK, 'n': len(st.draw(dataset)),
                       'example': st.class_params(dataset, st.draw(dataset)[0])}, sort_keys=True)
    path = out_dir/'settings.json'
    if not path.exists():
        tmp = out_dir/f'settings_{os.getpid()}.tmp'
        tmp.write_text(info)
        tmp.rename(path)
    if path.read_text() != info:
        raise RuntimeError(f'{out_dir} was made with other settings; move it away or restore them')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('dataset')
    parser.add_argument('--minutes', type=float, default=None)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()

    t0 = time.time()
    minutes = st.minutes_left(MARGIN) if args.minutes is None else args.minutes
    deadline = t0 + 60*minutes
    rank, size, _ = st.rank_and_size()
    if size == 1 and int(os.environ.get('SLURM_NNODES', 1)) > 1:
        raise RuntimeError('several nodes but only one task seen: start this script with ibrun')
    workers = args.workers or max(1, available_cores()//N_THREADS)

    x = st.draw(args.dataset)
    if args.limit:
        x = x[:args.limit]
    out_dir = st.WORK/'chunks'/args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_settings(args.dataset, out_dir)

    n_chunks = int(np.ceil(len(x)/CHUNK))
    done = {int(p.stem[6:]) for p in out_dir.glob('chunk_*.npz')}
    mine = [k for k in range(rank, n_chunks, size) if k not in done]  # fixed share per task
    print(f'[{rank}/{size}] {args.dataset}: {len(x)} models, {n_chunks} chunks, {len(done)} done, '
          f'{len(mine)} for this task, {workers} workers x {N_THREADS} threads', flush=True)

    n_failed = n_retried = n_done = crashes = 0
    while mine and time.time() < deadline:
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context('fork')) as pool:
                jobs = [pool.submit(run_chunk, args.dataset, k, x[k*CHUNK:(k+1)*CHUNK], out_dir,
                                    deadline) for k in mine]
                for job in as_completed(jobs):
                    result = job.result()
                    if result is None:
                        continue
                    n_done += 1
                    n_failed += result[1]
                    n_retried += result[2]
                    if n_done % max(1, len(mine)//50) == 0:
                        rate = n_done/(time.time() - t0)*60
                        print(f'[{rank}] {n_done}/{len(mine)} chunks  {result[3]:.1f} s/model  '
                              f'failed={n_failed} retried={n_retried}  '
                              f'{(len(mine) - n_done)/rate:.0f} min left', flush=True)
        except BrokenProcessPool:
            crashes += 1
            print(f'[{rank}] CLASS crashed a worker ({crashes}/{MAX_CRASHES})', flush=True)
            if crashes >= MAX_CRASHES:
                raise RuntimeError(f'repeated hard crashes in {args.dataset}; rerun with '
                                   '--workers 1 to find the model responsible')
        mine = [k for k in mine if not (out_dir/f'chunk_{k:05d}.npz').exists()]

    state = 'COMPLETE' if not mine else f'STOPPED with {len(mine)} chunks left: submit again'
    print(f'[{rank}] {state}. {n_done} chunks in {(time.time() - t0)/60:.1f} min, '
          f'failed={n_failed}, retried={n_retried}', flush=True)


if __name__ == '__main__':
    main()
