"""Train one network: python train.py <scheme> <spectrum|derived> [options]

  python train.py lcdm tt --seed 1 --minutes 110

Method
  Split      80/10/10 random split with a fixed seed; the training part is reshuffled every epoch.
  Loss       mean of (2 ell+1)/2*(prediction - truth)^2 on standardised spectra; plain MSE for the
             derived parameters.
  Optimizer  Adam (epsilon = 1e-7) with per-variable gradient clipping at norm 1. No weight limit.
  Schedule   learning rate 1e-4 -> 1e-5 -> 1e-6. A stage ends when the smoothed validation loss
             improves by less than 3% over 1000 epochs; the end of the last stage ends the run.
  Result     weights of the epoch with the lowest validation loss. The test split is scored once.

The full state is saved regularly and at the time limit. Rerunning the same command resumes, and
gives the same result as an uninterrupted run. Output: $CMBVERSE_WORK/runs/<name>/
"""
import argparse
import csv
import json
import os
import shutil
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf

import settings as st
from emulator import Emulator

# On A100 GPUs TensorFlow multiplies matrices in TensorFloat-32 by default, which keeps about
# three digits. That noise was larger than the errors being fitted: in batches of 512 the geo TE
# loss read 0.030 where full precision gives 0.0028, and training stopped improving early.
tf.config.experimental.enable_tensor_float_32_execution(False)

# ---- configuration ---------------------------------------------------------
SPLIT_SEED = 12345
BATCH = 512
RATES = [1e-4, 1e-5, 1e-6]
STOP_GAIN = 0.03  # smallest useful improvement of the validation loss ...
STOP_SPAN = 1000  # ... over this many epochs
STOP_WINDOW = 200  # epochs in the running median that smooths the validation loss
MAX_EPOCHS = 40_000  # safety limit only
SAVE_MINUTES = 5
MARGIN = 5  # minutes kept free at the end of a job


def load_targets(scheme, target):
    """Return (x, y, mode, loss weights) for one network. y is physical (ratio for mnu)."""
    path = st.WORK/'datasets'/f'{scheme}.npz'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: run generate_data.py and merge_data.py first')
    d = np.load(path)
    x, nodes = d['x'], d['nodes']
    if target == 'derived':
        return x, d['derived'], 'linear', np.ones(d['derived'].shape[1])
    if target not in st.SCHEMES[scheme]['specs']:
        raise ValueError(f'{scheme} has no {target!r} network; choose from '
                         f'{st.SCHEMES[scheme]["specs"] + ["derived"]}')
    y = d['D'][:, st.SPECTRA.index(target)].astype(np.float64)
    weights = (2*nodes + 1)/2
    if scheme == 'mnu':
        massless = np.where(x[:, 0] == 0)[0]
        if len(massless) != 1:
            raise RuntimeError('the M_nu = 0 model is missing from the mnu dataset')
        return x, y/y[massless[0]], 'ratio', weights
    return x, y, 'linear' if target == 'te' else 'log', weights


def split_indices(n):
    """Fixed random 80/10/10 split. Returns (train, val, test)."""
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    n_val = int(0.1*n)
    n_fit = int(0.9*n)
    return order[n_val:n_fit], order[:n_val], order[n_fit:]


FIXED = 1e-5  # a derived parameter whose relative spread is below this is treated as constant


def varies(values, tol=1e-9):
    """Which columns differ between models by more than rounding (relative spread above tol)."""
    return values.std(axis=0) > tol*np.abs(values.mean(axis=0)) + 1e-300


def scale(values, tol=1e-9):
    """Mean and standard deviation; columns that do not vary get std = 1."""
    return values.mean(axis=0), np.where(varies(values, tol), values.std(axis=0), 1.0)


def stage_is_finished(val, stage_start):
    """True when the smoothed validation loss of this stage has stopped improving usefully."""
    v = np.asarray(val[stage_start:])
    if len(v) < STOP_SPAN + STOP_WINDOW:
        return False
    now = np.median(v[-STOP_WINDOW:])
    before = np.median(v[-STOP_SPAN-STOP_WINDOW:-STOP_SPAN])
    return now > (1 - STOP_GAIN)*before


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('scheme')
    parser.add_argument('target')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--minutes', type=float, default=None, help='stop and save after this')
    parser.add_argument('--optimizer', choices=['adam', 'amsgrad'], default='adam',
                        help='amsgrad: the CONNECT setting (epsilon = 1e-4), for comparison')
    parser.add_argument('--max-epochs', type=int, default=MAX_EPOCHS)
    parser.add_argument('--tag', default='', help='suffix for the run name')
    args = parser.parse_args()

    t0 = time.time()
    minutes = st.minutes_left(MARGIN) if args.minutes is None else args.minutes
    name = f'{args.scheme}_{args.target}_seed{args.seed}{args.tag}'
    run_dir = st.WORK/'runs'/name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir/'result.json').exists():
        print(f'{name}: already finished')
        return

    # ---- data --------------------------------------------------------------
    x, y, mode, weights = load_targets(args.scheme, args.target)
    i_train, i_val, i_test = split_indices(len(x))
    z = np.log(y) if mode == 'log' else y
    x_mean, x_std = scale(x[i_train])
    tol = FIXED if args.target == 'derived' else 1e-9
    y_mean, y_std = scale(z[i_train], tol)  # training rows only
    scalings = dict(x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std)
    if args.target == 'derived':
        # A parameter that is the same in every model is returned as that value. With std = 1 the
        # network's error, about 1e-5, was added to it: harmless for YHe, not for A_s = 2.1e-9.
        # The same holds for 100*theta_s where it is held fixed (neutrino, mnu): CLASS returns it
        # with a scatter of 7e-7. Scaled by that scatter it was noise that dominated the loss, and
        # the other parameters came out 50 times less accurate than on the other pages.
        scalings['y_std'] = np.where(varies(z[i_train], tol), y_std, 0.0)
    z = ((z - y_mean)/y_std).astype(np.float32)
    x = x.astype(np.float32)

    n_steps = len(i_train)//BATCH  # the few left-over models change every epoch
    x_tr, z_tr = tf.constant(x[i_train]), tf.constant(z[i_train])
    x_va, z_va = tf.constant(x[i_val]), tf.constant(z[i_val])
    w = tf.constant(weights, tf.float32)

    # ---- network and optimizer ---------------------------------------------
    net = Emulator(x.shape[1], z.shape[1], mode, seed=args.seed, scalings=scalings)
    variables = list(net.trainable_variables)
    options = dict(epsilon=1e-7)
    if args.optimizer == 'amsgrad':
        options = dict(epsilon=1e-4, amsgrad=True)
    opt = tf.keras.optimizers.Adam(learning_rate=RATES[0], clipnorm=1.0, **options)
    opt.build(variables)
    best = [tf.Variable(v, trainable=False) for v in variables]

    def loss_fn(xb, zb):
        return tf.reduce_mean(w*tf.square(net.standardised(xb) - zb))

    @tf.function(jit_compile=True)
    def train_epoch(batches):
        total = tf.constant(0.0)
        for i in tf.range(n_steps):
            xb, zb = tf.gather(x_tr, batches[i]), tf.gather(z_tr, batches[i])
            with tf.GradientTape() as tape:
                loss = loss_fn(xb, zb)
            opt.apply_gradients(zip(tape.gradient(loss, variables), variables))
            total += loss
        return total/tf.cast(n_steps, tf.float32)

    val_loss_fn = tf.function(lambda: loss_fn(x_va, z_va), jit_compile=True)

    # ---- resume ------------------------------------------------------------
    ckpt = tf.train.Checkpoint(net=net, opt=opt, best=best)
    state = dict(epoch=0, stage=0, stage_start=0, best_val=np.inf, best_epoch=0, minutes=0.0,
                 cuts=[], optimizer=args.optimizer)
    history = []  # rows: train loss, validation loss, learning rate
    saved = sorted(run_dir.glob('state_*'))
    if saved:
        state = json.loads((saved[-1]/'state.json').read_text())
        if state['optimizer'] != args.optimizer:
            raise RuntimeError(f'{name} was started with {state["optimizer"]}; use another --tag')
        history = np.load(saved[-1]/'history.npy').tolist()
        ckpt.read(str(saved[-1]/'ckpt')).assert_existing_objects_matched()
        print(f'{name}: resuming at epoch {state["epoch"]}', flush=True)
    vals = [row[1] for row in history]
    opt.learning_rate.assign(RATES[state['stage']])
    minutes_before = state['minutes']

    def save():
        """Write the full state to a new folder, then drop older ones."""
        state['minutes'] = minutes_before + (time.time() - t0)/60
        final = run_dir/f'state_{state["epoch"]:06d}'
        if final.exists():
            return
        tmp = run_dir/'tmp_state'
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        ckpt.write(str(tmp/'ckpt'))
        np.save(tmp/'history.npy', np.array(history))
        (tmp/'state.json').write_text(json.dumps(state))
        tmp.rename(final)
        for old in sorted(run_dir.glob('state_*'))[:-2]:
            shutil.rmtree(old)

    # ---- training ----------------------------------------------------------
    gpus = tf.config.list_physical_devices('GPU')
    print(f'{name}: {len(i_train)} training models, {z.shape[1]} outputs ({mode}), {n_steps} steps '
          f'per epoch, {args.optimizer}, {len(gpus)} GPU', flush=True)
    finished = False
    last_save = t_report = time.time()
    e_report = state['epoch']
    while state['epoch'] < args.max_epochs:
        # The order depends only on (seed, epoch), so a resumed run repeats it exactly
        order = np.random.default_rng([args.seed, state['epoch']]).permutation(len(i_train))
        batches = tf.constant(order[:n_steps*BATCH].reshape(n_steps, BATCH), tf.int32)
        loss, val = float(train_epoch(batches)), float(val_loss_fn())
        if not (np.isfinite(loss) and np.isfinite(val)):
            raise RuntimeError(f'{name}: loss is not finite at epoch {state["epoch"] + 1} '
                               f'(train {loss}, val {val}); the last saved state is kept')
        state['epoch'] += 1
        history.append([loss, val, RATES[state['stage']]])
        vals.append(val)
        if val < state['best_val']:
            state['best_val'], state['best_epoch'] = val, state['epoch']
            for b, v in zip(best, variables):
                b.assign(v)

        if stage_is_finished(vals, state['stage_start']):
            state['cuts'].append(state['epoch'])
            print(f'{name}: learning rate {RATES[state["stage"]]:g} finished at epoch '
                  f'{state["epoch"]}, best validation loss {state["best_val"]:.4g}', flush=True)
            if state['stage'] == len(RATES) - 1:
                finished = True
                break
            state['stage'] += 1
            state['stage_start'] = state['epoch']
            opt.learning_rate.assign(RATES[state['stage']])

        now = time.time()
        if now - t_report > 60 or state['epoch'] == 1:
            print(f'{name}: epoch {state["epoch"]:>6d}  train {loss:.4g}  val {val:.4g}  '
                  f'best {state["best_val"]:.4g}  lr {RATES[state["stage"]]:g}  '
                  f'{(now - t_report)/max(1, state["epoch"] - e_report):.2f} s/epoch', flush=True)
            t_report, e_report = now, state['epoch']
        if now - last_save > 60*SAVE_MINUTES:
            save()
            last_save = now
        if now - t0 > 60*minutes:
            break

    save()
    with open(run_dir/'history.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'learning_rate'])
        writer.writerows([[i + 1, *row] for i, row in enumerate(history)])
    if not finished and state['epoch'] < args.max_epochs:
        print(f'{name}: PAUSED at epoch {state["epoch"]}; submit again to continue', flush=True)
        return

    # ---- result ------------------------------------------------------------
    for b, v in zip(best, variables):
        v.assign(b)
    test = float(loss_fn(tf.constant(x[i_test]), tf.constant(z[i_test])))
    np.savez(run_dir/'weights.npz', **scalings,
             **{f'v{i:03d}': v.numpy() for i, v in enumerate(variables)})
    np.savez(run_dir/'split.npz', train=i_train, val=i_val, test=i_test)
    result = dict(name=name, scheme=args.scheme, target=args.target, seed=args.seed, mode=mode,
                  n_in=int(x.shape[1]), n_out=int(z.shape[1]), converged=finished,
                  epochs=state['epoch'], cuts=state['cuts'], best_epoch=state['best_epoch'],
                  val_loss=state['best_val'], test_loss=test, optimizer=args.optimizer,
                  minutes=round(state['minutes'], 1))
    (run_dir/'result.json').write_text(json.dumps(result, indent=1))
    print(f'{name}: DONE {"converged" if finished else "at the epoch limit"}, {result}', flush=True)


if __name__ == '__main__':
    main()
