"""
Pure-NumPy JST model implementations (Perceptron, Adaline, LVQ, ELM, MLP, ResMLP).

Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
  - Alif Negifta Wibawaputra (245150200111066)
  - Adidharma Dewabrata (245150200111072)
  - Neval Pradipta Harimurti (245150207111065)

[DEKLARASI PENGGUNAAN AI - CIF65318]:
Seluruh kelas inti JST pada modul ini (`NumPyPerceptron`, `NumPyAdaline`, `NumPyLVQ`, `NumPyELM`,
`NumPyMLP`, dan `NumPyResMLP` — mencakup inisialisasi bobot, forward pass, perhitungan loss/error,
komputasi gradien, backpropagation/aturan delta/Ridge solver, BatchNorm, AdamW, dan EMA) disusun
dengan bantuan AI Generatif sebagai asisten pemrograman dan telah ditinjau, diuji, serta dipahami
oleh seluruh anggota tim.
"""

import copy
import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_logloss(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Compute multiclass negative log-likelihood."""
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    return float(-np.mean(np.log(p)))


class NumPyPerceptron:
    """Mini-batch Multiclass Perceptron using error-driven delta updates."""

    def __init__(self, n_features: int, n_classes: int = 10, lr: float = 0.01, seed: int = 42):
        self.n_classes = n_classes
        self.lr = lr
        self.rng = np.random.default_rng(seed)
        self.W = np.zeros((n_features, n_classes), dtype=np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W + self.b

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 15, batch_size: int = 256):
        n = len(X)
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = X[idx], y[idx]
                preds = np.argmax(self.forward(xb), axis=1)
                wrong = preds != yb
                if not np.any(wrong):
                    continue
                xw, yw, pw = xb[wrong], yb[wrong], preds[wrong]
                dw, db = np.zeros_like(self.W), np.zeros_like(self.b)
                for c in range(self.n_classes):
                    pos, neg = (yw == c), (pw == c)
                    if np.any(pos):
                        dw[:, c] += xw[pos].sum(axis=0)
                        db[c] += pos.sum()
                    if np.any(neg):
                        dw[:, c] -= xw[neg].sum(axis=0)
                        db[c] -= neg.sum()
                scale = self.lr / len(xb)
                self.W += scale * dw
                self.b += scale * db
        return self


class NumPyAdaline:
    """Multiclass Adaline (Widrow-Hoff LMS delta rule) with L2 regularization."""

    def __init__(self, n_features: int, n_classes: int = 10, lr: float = 0.02, reg: float = 1e-4, seed: int = 42):
        self.n_classes = n_classes
        self.lr = lr
        self.reg = reg
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(0.0, 0.01, size=(n_features, n_classes)).astype(np.float32)
        self.b = np.zeros((1, n_classes), dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W + self.b

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 20, batch_size: int = 512):
        n = len(X)
        y_oh = np.zeros((n, self.n_classes), dtype=np.float32)
        y_oh[np.arange(n), y] = 1.0
        for ep in range(epochs):
            lr_t = self.lr * (0.95 ** ep)
            perm = self.rng.permutation(n)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = X[idx], y_oh[idx]
                err = self.forward(xb) - yb
                self.W -= lr_t * ((xb.T @ err) / len(xb) + self.reg * self.W)
                self.b -= lr_t * np.mean(err, axis=0, keepdims=True)
        return self


class NumPyLVQ:
    """Learning Vector Quantization (LVQ1 and LVQ2.1) in pure NumPy."""

    def __init__(
        self, n_classes: int = 10, protos_per_class: int = 15, lr0: float = 0.04, mode: str = "lvq1", window: float = 0.25, seed: int = 42
    ):
        self.n_classes = n_classes
        self.protos_per_class = protos_per_class
        self.lr0 = lr0
        self.mode = mode
        self.window = window
        self.rng = np.random.default_rng(seed)
        self.prototypes = None
        self.proto_labels = None

    def _init_prototypes(self, X: np.ndarray, y: np.ndarray):
        protos, labels = [], []
        for c in range(self.n_classes):
            chosen = self.rng.choice(np.where(y == c)[0], size=self.protos_per_class, replace=False)
            protos.append(X[chosen].copy())
            labels.extend([c] * self.protos_per_class)
        self.prototypes = np.vstack(protos).astype(np.float32)
        self.proto_labels = np.array(labels, dtype=np.int64)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 8):
        self._init_prototypes(X, y)
        n = len(X)
        thresh = (1.0 - self.window) / (1.0 + self.window)
        for ep in range(1, epochs + 1):
            lr = self.lr0 * (1.0 - (ep - 1) / epochs)
            for idx in self.rng.permutation(n):
                x, target = X[idx], y[idx]
                d2 = np.sum((self.prototypes - x) ** 2, axis=1)
                if self.mode == "lvq1":
                    w1 = int(np.argmin(d2))
                    step = lr * (x - self.prototypes[w1])
                    self.prototypes[w1] += step if self.proto_labels[w1] == target else -step
                else:
                    top2 = np.argpartition(d2, 2)[:2]
                    w1, w2 = (int(top2[1]), int(top2[0])) if d2[top2[1]] < d2[top2[0]] else (int(top2[0]), int(top2[1]))
                    d1, d2v = float(np.sqrt(d2[w1] + 1e-8)), float(np.sqrt(d2[w2] + 1e-8))
                    c1, c2 = self.proto_labels[w1], self.proto_labels[w2]
                    if c1 != c2 and (c1 == target or c2 == target) and (d1 / (d2v + 1e-8)) > thresh:
                        if c1 == target:
                            self.prototypes[w1] += lr * (x - self.prototypes[w1])
                            self.prototypes[w2] -= lr * (x - self.prototypes[w2])
                        else:
                            self.prototypes[w2] += lr * (x - self.prototypes[w2])
                            self.prototypes[w1] -= lr * (x - self.prototypes[w1])
                    else:
                        step = lr * (x - self.prototypes[w1])
                        self.prototypes[w1] += step if c1 == target else -step
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        d2 = np.sum(X * X, axis=1, keepdims=True) + np.sum(self.prototypes * self.prototypes, axis=1)[None, :] - 2.0 * (X @ self.prototypes.T)
        scores = np.zeros((len(X), self.n_classes), dtype=np.float32)
        for c in range(self.n_classes):
            scores[:, c] = -np.min(d2[:, self.proto_labels == c], axis=1)
        return scores


class NumPyELM:
    """Extreme Learning Machine solved analytically via Ridge Moore-Penrose pseudoinverse."""

    def __init__(self, n_hidden: int = 5000, reg: float = 3.0, activation: str = "relu", seed: int = 42):
        self.n_hidden = n_hidden
        self.reg = reg
        self.activation = activation
        self.seed = seed
        self.W = self.b = self.beta = None

    def _activate(self, Z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0.0, Z)
        if self.activation == "lrelu":
            return np.where(Z > 0.0, Z, 0.1 * Z)
        if self.activation == "tanh":
            return np.tanh(Z)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(Z, -30.0, 30.0)))
        raise ValueError(self.activation)

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int = 10):
        rng = np.random.default_rng(self.seed)
        d = X.shape[1]
        scale = np.sqrt(2.0 / d) if self.activation in ("relu", "lrelu") else np.sqrt(1.0 / d)
        self.W = rng.normal(0.0, scale, size=(d, self.n_hidden)).astype(np.float32)
        self.b = rng.normal(0.0, 0.1, size=(1, self.n_hidden)).astype(np.float32)
        h = self._activate(X @ self.W + self.b)
        y_oh = np.zeros((len(y), n_classes), dtype=np.float32)
        y_oh[np.arange(len(y)), y] = 1.0
        hth = (h.T @ h).astype(np.float64)
        hth[np.diag_indices_from(hth)] += self.reg
        self.beta = np.linalg.solve(hth, (h.T @ y_oh).astype(np.float64)).astype(np.float32)
        return self

    def forward(self, X: np.ndarray) -> np.ndarray:
        return self._activate(X @ self.W + self.b) @ self.beta


class NumPyMLP:
    """Flexible MLP-Backpropagation with BatchNorm, Dropout, Label Smoothing, and SGD/Adam/AdamW."""

    def __init__(
        self, layer_dims, activation="lrelu", use_bn=True, dropout_rates=None,
        optimizer="adamw", momentum_sgd=0.0, weight_decay=2e-4, label_smoothing=0.05, seed=42
    ):
        self.rng = np.random.default_rng(seed)
        self.layer_dims = layer_dims
        self.n_layers = len(layer_dims) - 1
        self.activation = activation
        self.use_bn = use_bn
        self.dropout_rates = dropout_rates if dropout_rates is not None else [0.0] * (self.n_layers - 1)
        self.optimizer = optimizer
        self.momentum_sgd = momentum_sgd
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.params, self.bn_running, self.m, self.v = {}, {}, {}, {}
        self.t = 0
        for l in range(1, self.n_layers + 1):
            in_d, out_d = layer_dims[l - 1], layer_dims[l]
            std = np.sqrt(2.0 / in_d) if (l < self.n_layers and activation in ("relu", "lrelu", "silu")) else np.sqrt(1.0 / in_d)
            self.params[f"W{l}"] = self.rng.normal(0.0, std, size=(in_d, out_d)).astype(np.float32)
            self.params[f"b{l}"] = np.zeros((1, out_d), dtype=np.float32)
            if l < self.n_layers and self.use_bn:
                self.params[f"gamma{l}"] = np.ones((1, out_d), dtype=np.float32)
                self.params[f"beta{l}"] = np.zeros((1, out_d), dtype=np.float32)
                self.bn_running[f"mean{l}"] = np.zeros((1, out_d), dtype=np.float32)
                self.bn_running[f"var{l}"] = np.ones((1, out_d), dtype=np.float32)
        for k, val in self.params.items():
            self.m[k], self.v[k] = np.zeros_like(val), np.zeros_like(val)

    def _act_f(self, z):
        if self.activation == "relu":
            return np.maximum(0.0, z)
        if self.activation == "lrelu":
            return np.where(z > 0.0, z, 0.1 * z)
        if self.activation == "silu":
            s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return z * s
        if self.activation == "tanh":
            return np.tanh(z)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def _act_b(self, z):
        if self.activation == "relu":
            return (z > 0.0).astype(np.float32)
        if self.activation == "lrelu":
            return np.where(z > 0.0, 1.0, 0.1).astype(np.float32)
        if self.activation == "silu":
            s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return (s * (1.0 + z * (1.0 - s))).astype(np.float32)
        if self.activation == "tanh":
            t = np.tanh(z)
            return (1.0 - t * t).astype(np.float32)
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return (s * (1.0 - s)).astype(np.float32)

    def forward(self, X, training=True):
        cache = {"A0": X}
        a = X
        eps, bn_mom = 1e-5, 0.9
        for l in range(1, self.n_layers + 1):
            z = a @ self.params[f"W{l}"] + self.params[f"b{l}"]
            if l < self.n_layers:
                if self.use_bn:
                    if training:
                        mu, var = np.mean(z, axis=0, keepdims=True), np.var(z, axis=0, keepdims=True)
                        self.bn_running[f"mean{l}"] = bn_mom * self.bn_running[f"mean{l}"] + (1.0 - bn_mom) * mu
                        self.bn_running[f"var{l}"] = bn_mom * self.bn_running[f"var{l}"] + (1.0 - bn_mom) * var
                    else:
                        mu, var = self.bn_running[f"mean{l}"], self.bn_running[f"var{l}"]
                    inv_std = 1.0 / np.sqrt(var + eps)
                    z_norm = (z - mu) * inv_std
                    z_in = self.params[f"gamma{l}"] * z_norm + self.params[f"beta{l}"]
                    cache[f"Z_norm{l}"], cache[f"inv_std{l}"] = z_norm, inv_std
                else:
                    z_in = z
                cache[f"Z_in{l}"] = z_in
                h = self._act_f(z_in)
                dr = self.dropout_rates[l - 1]
                if training and dr > 0.0:
                    mask = (self.rng.random(h.shape) >= dr).astype(np.float32) / (1.0 - dr)
                    h = h * mask
                    cache[f"mask{l}"] = mask
                a = h
            else:
                a = z
            cache[f"A{l}"] = a
        return a, cache

    def backward_and_step(self, cache, y_true, lr):
        n, c = y_true.shape[0], self.layer_dims[-1]
        probs = softmax(cache[f"A{self.n_layers}"])
        y_smooth = np.full((n, c), self.label_smoothing / c, dtype=np.float32)
        y_smooth[np.arange(n), y_true] += 1.0 - self.label_smoothing
        loss = float(-np.sum(y_smooth * np.log(np.clip(probs, 1e-8, 1.0))) / n)
        d_a = (probs - y_smooth) / n
        grads = {}
        for l in range(self.n_layers, 0, -1):
            if l < self.n_layers:
                if self.dropout_rates[l - 1] > 0.0:
                    d_a = d_a * cache[f"mask{l}"]
                d_z_in = d_a * self._act_b(cache[f"Z_in{l}"])
                if self.use_bn:
                    z_norm, inv_std, gamma = cache[f"Z_norm{l}"], cache[f"inv_std{l}"], self.params[f"gamma{l}"]
                    grads[f"gamma{l}"] = np.sum(d_z_in * z_norm, axis=0, keepdims=True)
                    grads[f"beta{l}"] = np.sum(d_z_in, axis=0, keepdims=True)
                    d_z_norm = d_z_in * gamma
                    d_z = (1.0 / n) * inv_std * (
                        n * d_z_norm - np.sum(d_z_norm, axis=0, keepdims=True) - z_norm * np.sum(d_z_norm * z_norm, axis=0, keepdims=True)
                    )
                else:
                    d_z = d_z_in
            else:
                d_z = d_a
            grads[f"W{l}"] = cache[f"A{l - 1}"].T @ d_z
            grads[f"b{l}"] = np.sum(d_z, axis=0, keepdims=True)
            d_a = d_z @ self.params[f"W{l}"].T
        self.t += 1
        if self.optimizer == "sgd":
            for k, g in grads.items():
                self.m[k] = self.momentum_sgd * self.m[k] + g
                self.params[k] -= lr * self.m[k]
        else:
            b1, b2, eps = 0.9, 0.999, 1e-8
            bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
            for k, g in grads.items():
                self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
                self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
                mh, vh = self.m[k] / bc1, self.v[k] / bc2
                wd = self.weight_decay * self.params[k] if (self.optimizer == "adamw" and k.startswith("W")) else 0.0
                self.params[k] -= lr * (mh / (np.sqrt(vh) + eps) + wd)
        return loss

    def predict_proba(self, X, batch_size=2048):
        return np.vstack([softmax(self.forward(X[i : i + batch_size], training=False)[0]) for i in range(0, len(X), batch_size)])


class NumPyResMLP:
    """Residual MLP-Backpropagation with BatchNorm, Dropout, AdamW, and Exponential Moving Average (EMA)."""

    def __init__(
        self, in_dim: int, width: int = 512, bottleneck: int = 256, n_classes: int = 10,
        activation: str = "lrelu", drop_in: float = 0.25, drop_res: float = 0.25, drop_bot: float = 0.15,
        weight_decay: float = 3e-4, label_smoothing: float = 0.05, ema_decay: float = 0.992, seed: int = 42
    ):
        self.rng = np.random.default_rng(seed)
        self.n_classes = n_classes
        self.activation = activation
        self.drop_in, self.drop_res, self.drop_bot = drop_in, drop_res, drop_bot
        self.weight_decay, self.label_smoothing, self.ema_decay = weight_decay, label_smoothing, ema_decay
        dims = [("in", in_dim, width, True), ("r1", width, width, True), ("r2", width, width, True), ("bot", width, bottleneck, True), ("out", bottleneck, n_classes, False)]
        self.params, self.bn_running, self.m, self.v = {}, {}, {}, {}
        self.t = 0
        for name, d_in, d_out, has_bn in dims:
            std = np.sqrt(2.0 / d_in) if has_bn else np.sqrt(1.0 / d_in)
            if name == "r2":
                std *= 0.5
            self.params[f"W_{name}"] = self.rng.normal(0.0, std, size=(d_in, d_out)).astype(np.float32)
            self.params[f"b_{name}"] = np.zeros((1, d_out), dtype=np.float32)
            if has_bn:
                self.params[f"g_{name}"] = np.ones((1, d_out), dtype=np.float32)
                self.params[f"bt_{name}"] = np.zeros((1, d_out), dtype=np.float32)
                self.bn_running[f"m_{name}"] = np.zeros((1, d_out), dtype=np.float32)
                self.bn_running[f"v_{name}"] = np.ones((1, d_out), dtype=np.float32)
        for k, val in self.params.items():
            self.m[k], self.v[k] = np.zeros_like(val), np.zeros_like(val)
        self.ema_params, self.ema_bn = copy.deepcopy(self.params), copy.deepcopy(self.bn_running)

    def _act_f(self, z):
        if self.activation == "silu":
            s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return z * s
        return np.where(z > 0.0, z, 0.1 * z)

    def _act_b(self, z):
        if self.activation == "silu":
            s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            return (s * (1.0 + z * (1.0 - s))).astype(np.float32)
        return np.where(z > 0.0, 1.0, 0.1).astype(np.float32)

    def _bn_forward(self, z, name, training, use_ema=False):
        params = self.ema_params if use_ema else self.params
        bn_run = self.ema_bn if use_ema else self.bn_running
        if training:
            mu, var = np.mean(z, axis=0, keepdims=True), np.var(z, axis=0, keepdims=True)
            self.bn_running[f"m_{name}"] = 0.9 * self.bn_running[f"m_{name}"] + 0.1 * mu
            self.bn_running[f"v_{name}"] = 0.9 * self.bn_running[f"v_{name}"] + 0.1 * var
        else:
            mu, var = bn_run[f"m_{name}"], bn_run[f"v_{name}"]
        inv_std = 1.0 / np.sqrt(var + 1e-5)
        zn = (z - mu) * inv_std
        return params[f"g_{name}"] * zn + params[f"bt_{name}"], zn, inv_std

    def _bn_backward(self, d_out, zn, inv_std, name, grads):
        n = d_out.shape[0]
        grads[f"g_{name}"] = np.sum(d_out * zn, axis=0, keepdims=True)
        grads[f"bt_{name}"] = np.sum(d_out, axis=0, keepdims=True)
        dzn = d_out * self.params[f"g_{name}"]
        return (1.0 / n) * inv_std * (n * dzn - np.sum(dzn, axis=0, keepdims=True) - zn * np.sum(dzn * zn, axis=0, keepdims=True))

    def forward(self, X, training=True, use_ema=False):
        p = self.ema_params if use_ema else self.params
        c = {"X": X}
        bn_in, c["zn_in"], c["is_in"] = self._bn_forward(X @ p["W_in"] + p["b_in"], "in", training, use_ema)
        c["bn_in"] = bn_in
        h0 = self._act_f(bn_in)
        if training and self.drop_in > 0.0:
            c["m_in"] = (self.rng.random(h0.shape) >= self.drop_in).astype(np.float32) / (1.0 - self.drop_in)
            h0 = h0 * c["m_in"]
        c["h0"] = h0
        bn_r1, c["zn_r1"], c["is_r1"] = self._bn_forward(h0 @ p["W_r1"] + p["b_r1"], "r1", training, use_ema)
        c["bn_r1"] = bn_r1
        u1 = self._act_f(bn_r1)
        if training and self.drop_res > 0.0:
            c["m_r1"] = (self.rng.random(u1.shape) >= self.drop_res).astype(np.float32) / (1.0 - self.drop_res)
            u1 = u1 * c["m_r1"]
        c["u1"] = u1
        bn_r2, c["zn_r2"], c["is_r2"] = self._bn_forward(u1 @ p["W_r2"] + p["b_r2"], "r2", training, use_ema)
        c["res_sum"] = bn_r2 + h0
        h1 = self._act_f(c["res_sum"])
        c["h1"] = h1
        bn_bot, c["zn_bot"], c["is_bot"] = self._bn_forward(h1 @ p["W_bot"] + p["b_bot"], "bot", training, use_ema)
        c["bn_bot"] = bn_bot
        h2 = self._act_f(bn_bot)
        if training and self.drop_bot > 0.0:
            c["m_bot"] = (self.rng.random(h2.shape) >= self.drop_bot).astype(np.float32) / (1.0 - self.drop_bot)
            h2 = h2 * c["m_bot"]
        c["h2"] = h2
        c["logits"] = h2 @ p["W_out"] + p["b_out"]
        return c["logits"], c

    def backward_and_step(self, c, y_target, lr):
        n = y_target.shape[0]
        probs = softmax(c["logits"])
        loss = float(-np.sum(y_target * np.log(np.clip(probs, 1e-8, 1.0))) / n)
        d_log = (probs - y_target) / n
        grads = {}
        grads["W_out"], grads["b_out"] = c["h2"].T @ d_log, np.sum(d_log, axis=0, keepdims=True)
        dh2 = d_log @ self.params["W_out"].T
        if self.drop_bot > 0.0:
            dh2 = dh2 * c["m_bot"]
        dz_bot = self._bn_backward(dh2 * self._act_b(c["bn_bot"]), c["zn_bot"], c["is_bot"], "bot", grads)
        grads["W_bot"], grads["b_bot"] = c["h1"].T @ dz_bot, np.sum(dz_bot, axis=0, keepdims=True)
        d_res_sum = (dz_bot @ self.params["W_bot"].T) * self._act_b(c["res_sum"])
        dz_r2 = self._bn_backward(d_res_sum, c["zn_r2"], c["is_r2"], "r2", grads)
        grads["W_r2"], grads["b_r2"] = c["u1"].T @ dz_r2, np.sum(dz_r2, axis=0, keepdims=True)
        du1 = dz_r2 @ self.params["W_r2"].T
        if self.drop_res > 0.0:
            du1 = du1 * c["m_r1"]
        dz_r1 = self._bn_backward(du1 * self._act_b(c["bn_r1"]), c["zn_r1"], c["is_r1"], "r1", grads)
        grads["W_r1"], grads["b_r1"] = c["h0"].T @ dz_r1, np.sum(dz_r1, axis=0, keepdims=True)
        dh0 = d_res_sum + (dz_r1 @ self.params["W_r1"].T)
        if self.drop_in > 0.0:
            dh0 = dh0 * c["m_in"]
        dz_in = self._bn_backward(dh0 * self._act_b(c["bn_in"]), c["zn_in"], c["is_in"], "in", grads)
        grads["W_in"], grads["b_in"] = c["X"].T @ dz_in, np.sum(dz_in, axis=0, keepdims=True)

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh, vh = self.m[k] / bc1, self.v[k] / bc2
            wd = self.weight_decay * self.params[k] if k.startswith("W_") else 0.0
            self.params[k] -= lr * (mh / (np.sqrt(vh) + eps) + wd)
            self.ema_params[k] = self.ema_decay * self.ema_params[k] + (1.0 - self.ema_decay) * self.params[k]
        for k in self.bn_running:
            self.ema_bn[k] = self.ema_decay * self.ema_bn[k] + (1.0 - self.ema_decay) * self.bn_running[k]
        return loss

    def make_targets(self, y_int: np.ndarray) -> np.ndarray:
        y_s = np.full((len(y_int), self.n_classes), self.label_smoothing / self.n_classes, dtype=np.float32)
        y_s[np.arange(len(y_int)), y_int] += 1.0 - self.label_smoothing
        return y_s

    def predict_proba(self, X: np.ndarray, batch_size: int = 2048, use_ema: bool = True) -> np.ndarray:
        return np.vstack([softmax(self.forward(X[i : i + batch_size], training=False, use_ema=use_ema)[0]) for i in range(0, len(X), batch_size)])

    def get_ema_state(self) -> dict:
        return {"ema_params": copy.deepcopy(self.ema_params), "ema_bn": copy.deepcopy(self.ema_bn)}

    def load_ema_state(self, state: dict):
        self.ema_params, self.ema_bn = copy.deepcopy(state["ema_params"]), copy.deepcopy(state["ema_bn"])
