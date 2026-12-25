"""The CMBverse network: 6 x 512 dense layers with the Alsing activation, as in CONNECT.

The network predicts standardised outputs. physical() undoes the standardisation:
  log     TT, EE and PP: ln D_ell is standardised
  linear  TE and the derived parameters
  ratio   neutrino-mass page: R = D_ell/D_ell(M_nu=0) = 1 + m_ncdm*g, so R = 1 exactly at M_nu = 0
"""
import numpy as np
import tensorflow as tf

N_LAYERS = 6
N_NODES = 512
EXP_CLIP = 80.0  # keeps the activation's exponential finite in float32


class Emulator(tf.Module):
    """Network plus its input and output scalings; every constant is saved with the weights."""

    def __init__(self, n_in, n_out, mode, seed=0, scalings=None):
        super().__init__()
        if mode not in ('log', 'linear', 'ratio'):
            raise ValueError(f'unknown mode {mode!r}; choose log, linear or ratio')
        self.mode = mode
        s = scalings or {}
        zeros, ones = np.zeros, np.ones
        self.x_mean = tf.Variable(s.get('x_mean', zeros(n_in)), trainable=False, dtype=tf.float32)
        self.x_std = tf.Variable(s.get('x_std', ones(n_in)), trainable=False, dtype=tf.float32)
        self.y_mean = tf.Variable(s.get('y_mean', zeros(n_out)), trainable=False, dtype=tf.float32)
        self.y_std = tf.Variable(s.get('y_std', ones(n_out)), trainable=False, dtype=tf.float32)

        # Glorot-normal initial values, with a different seed for every variable
        self._n_init = 0

        def new(shape):
            self._n_init += 1
            init = tf.keras.initializers.GlorotNormal(seed=1000*seed + self._n_init)
            return tf.Variable(init(shape, dtype=tf.float32))

        sizes = [n_in] + N_LAYERS*[N_NODES]
        self.W = [new((a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [new((N_NODES,)) for _ in range(N_LAYERS)]
        self.beta = [new((N_NODES,)) for _ in range(N_LAYERS)]
        self.gamma = [new((N_NODES,)) for _ in range(N_LAYERS)]
        self.W_out = new((N_NODES, n_out))
        self.b_out = new((n_out,))

    def raw(self, x):
        """Output layer for physical inputs x (N, n_in)."""
        h = (x - self.x_mean)/self.x_std
        for W, b, beta, gamma in zip(self.W, self.b, self.beta, self.gamma):
            h = tf.matmul(h, W) + b
            # Alsing activation, arXiv:1911.11778
            exponent = tf.clip_by_value(-beta*h, -EXP_CLIP, EXP_CLIP)
            h = (gamma + (1 - gamma)/(1 + tf.exp(exponent)))*h
        return tf.matmul(h, self.W_out) + self.b_out

    def standardised(self, x):
        """Prediction in the standardised space where the loss is defined."""
        u = self.raw(x)
        if self.mode == 'ratio':
            return (1 + x[:, :1]*u - self.y_mean)/self.y_std
        return u

    def physical(self, x):
        """Prediction in physical units."""
        u = self.raw(x)
        if self.mode == 'ratio':
            return 1 + x[:, :1]*u
        y = u*self.y_std + self.y_mean
        return tf.exp(y) if self.mode == 'log' else y
