"""Export the best networks for the website: python export.py [scheme ...]

Writes $CMBVERSE_WORK/export/<scheme>_<spectrum>/ (TensorFlow SavedModel) and <scheme>_meta.json.
Each model takes the raw inputs (N, n_inputs) and returns physical D_ell (ratios for mnu). As on the
present site, the TT model also returns the derived parameters, appended after the spectrum.
The meta file lists the multipoles and output slices that the site's emulator modules need.
"""
import json
import os
import sys

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf

import settings as st
from evaluate import best_run, load_network


class Served(tf.Module):
    """A spectrum network, with the derived-parameter network appended when given."""

    def __init__(self, net, derived=None):
        super().__init__()
        self.net = net
        self.derived = derived

    def predict(self, x):
        y = self.net.physical(x)
        if self.derived is None:
            return y
        return tf.concat([y, self.derived.physical(x)], axis=1)


def main():
    for scheme in sys.argv[1:] or list(st.SCHEMES):
        info = st.SCHEMES[scheme]
        runs = {target: best_run(scheme, target) for target in info['specs'] + ['derived']}
        missing = [target for target, run in runs.items() if run is None]
        if missing:
            print(f'{scheme}: skipped, not trained yet: {missing}')
            continue
        n_ell = len(st.NODES)
        x = st.draw(f'{scheme}_test')[:200].astype(np.float32)
        layout = {}
        for spec in info['specs']:
            net, _ = load_network(runs[spec])
            derived = load_network(runs['derived'])[0] if spec == 'tt' else None
            served = Served(net, derived)
            shape = [None, len(info['inputs'])]
            serve = tf.function(served.predict, input_signature=[tf.TensorSpec(shape, tf.float32)])
            out = st.WORK/'export'/f'{scheme}_{spec}'
            tf.saved_model.save(served, str(out), signatures=serve.get_concrete_function())

            # The saved model must reproduce the network
            loaded = tf.saved_model.load(str(out)).signatures['serving_default']
            y = list(loaded(tf.constant(x)).values())[0].numpy()
            expected = served.predict(tf.constant(x)).numpy()
            if not np.allclose(y, expected, rtol=1e-5):
                raise RuntimeError(f'{out} does not reproduce the trained network')
            layout[spec] = {'dl': [0, n_ell]}
            if derived is not None:
                layout[spec]['derived'] = [n_ell, n_ell + len(info['derived'])]
        meta = {'modelInputs': info['inputs'], 'perModel': layout, 'derivedNames': info['derived'],
                'ell': st.NODES.tolist(), 'runs': {k: v.name for k, v in runs.items()}}
        (st.WORK/'export'/f'{scheme}_meta.json').write_text(json.dumps(meta, indent=1))
        print(f'{scheme}: exported {info["specs"]}')


if __name__ == '__main__':
    main()
