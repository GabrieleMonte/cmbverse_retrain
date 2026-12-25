"""Compare the finished networks with independent CLASS spectra.

Usage: python evaluate.py [scheme ...]        (default: every scheme with a test set)
For each network the seed with the lowest validation loss is used, and listed as chosen.
Errors are the largest in each ell band, for the median | 95% | worst model:
  %   relative to D_ell (TT, EE, PP, ratios) or sqrt(TT*EE) (TE)
  CV  relative to the cosmic variance of one multipole (full sky); not shown for PP and ratios
Output: printed, and saved to $CMBVERSE_WORK/evaluation.json
"""
import json
import os
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np

import settings as st
from emulator import Emulator

BANDS = [(2, 30), (31, 2500), (2501, st.ELL_MAX)]


def load_network(run_dir):
    """Rebuild a finished network from its saved weights. Returns (network, result dict)."""
    info = json.loads((run_dir/'result.json').read_text())
    d = np.load(run_dir/'weights.npz')
    net = Emulator(info['n_in'], info['n_out'], info['mode'],
                   scalings={k: d[k] for k in ('x_mean', 'x_std', 'y_mean', 'y_std')})
    for i, v in enumerate(net.trainable_variables):
        v.assign(d[f'v{i:03d}'])
    return net, info


def best_run(scheme, target):
    """Folder of the seed with the lowest validation loss; None if there is no finished run."""
    runs = []
    for path in (st.WORK/'runs').glob(f'{scheme}_{target}_seed*/result.json'):
        info = json.loads(path.read_text())
        if path.parent.name == f'{scheme}_{target}_seed{info["seed"]}':  # skip tagged tests
            runs.append((info['val_loss'], path.parent))
    return min(runs, key=lambda r: r[0])[1] if runs else None


def groups(scheme, x):
    """Named subsets of the test set."""
    if scheme == 'lcdm':
        i = np.arange(len(x))
        return {'corners': i < 64, 'uniform': (i >= 64) & (i < 2064), 'near edges': i >= 2064}
    return {'all': np.ones(len(x), bool)}


def summary(err):
    return [float(np.median(err)), float(np.percentile(err, 95)), float(err.max())]


def main():
    report = {}
    for scheme in sys.argv[1:] or list(st.SCHEMES):
        path = st.WORK/'datasets'/f'{scheme}_test.npz'
        if not path.exists():
            print(f'{scheme}: no test set')
            continue
        d = np.load(path)
        x, D, nodes = d['x'], d['D'].astype(float), d['nodes']
        xf = x.astype(np.float32)
        subsets = groups(scheme, st.draw(f'{scheme}_test'))
        subsets = {k: v[d['row']] for k, v in subsets.items()}  # drop failed CLASS models
        for spec in st.SCHEMES[scheme]['specs']:
            run = best_run(scheme, spec)
            if run is None:
                print(f'{scheme} {spec}: not trained yet')
                continue
            net, info = load_network(run)
            pred = net.physical(xf).numpy().astype(float)
            j = st.SPECTRA.index(spec)
            truth, cv = D[:, j], None
            if scheme == 'mnu':
                truth = truth/truth[x[:, 0] == 0][0]
                size = truth
            else:
                TT, TE, EE = D[:, 0], D[:, 1], D[:, 2]
                size = np.sqrt(TT*EE) if spec == 'te' else truth
                var = TT*EE + TE**2 if spec == 'te' else 2*truth**2
                cv = np.sqrt(var/(2*nodes + 1))
            print(f'\n{scheme} {spec}: {run.name}, epoch {info["best_epoch"]}/{info["epochs"]}, '
                  f'val {info["val_loss"]:.4g}, test {info["test_loss"]:.4g}')
            for group, keep in subsets.items():
                for lo, hi in BANDS:
                    band = (nodes >= lo) & (nodes <= hi)
                    diff = np.abs(pred - truth)[keep][:, band]
                    row = {'percent': summary((100*diff/size[keep][:, band]).max(axis=1))}
                    text = '%  ' + ' | '.join(f'{v:8.3f}' for v in row['percent'])
                    if cv is not None:
                        row['cv'] = summary((diff/cv[keep][:, band]).max(axis=1))
                        text += '    CV ' + ' | '.join(f'{v:7.3f}' for v in row['cv'])
                    report[f'{scheme}/{spec}/{group}/{lo}-{hi}'] = row
                    print(f'  {group:>10s}  ell {lo:>4d}-{hi:<4d}  {text}')

        run = best_run(scheme, 'derived')
        if run is not None:
            net, info = load_network(run)
            err = np.abs(net.physical(xf).numpy() - d['derived'])/np.abs(d['derived'])*100
            print(f'\n{scheme} derived: {run.name}   % error, median | 95% | worst')
            for i, der in enumerate(st.SCHEMES[scheme]['derived']):
                finite = np.isfinite(err[:, i])
                if finite.any():
                    row = summary(err[finite, i])
                    report[f'{scheme}/derived/{der}'] = row
                    print(f'  {der:>13s}  ' + ' | '.join(f'{v:.4f}' for v in row))
    (st.WORK/'evaluation.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
