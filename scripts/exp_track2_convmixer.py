"""
Track 2 Breakthrough Experiment: Pure-NumPy Convolutional-Stem MLP-Mixer (ConvMixer-MLP)
Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
[DEKLARASI PENGGUNAAN AI - CIF65318]: Implementasi arsitektur eksperimental pure-NumPy
(`Conv2DStridedNHWC`, `MixerBlock`, `LayerNormLast`, `FastBN2D`, forward/backward/AdamW+EMA)
disusun dengan bantuan AI Generatif dan diverifikasi oleh tim.
Grounded in:
  - Xiao et al. (NeurIPS 2021): "Early Convolutions Help Transformers See Better" (Strided Conv Stem)
  - Tolstikhin et al. (NeurIPS 2021): "MLP-Mixer: An all-MLP Architecture for Vision" (Token + Channel Mixing)
  - Zhong et al. (AAAI 2020): "Random Erasing Data Augmentation"
  - Zhang et al. (ICLR 2018): "mixup: Beyond Empirical Risk Minimization"

Architecture (100% Pure NumPy, NHWC layout, trained on RAW unblurred 28x28 images):
  - ConvStem 1: Conv 5x5 stride=2 (1 -> 32)  -> 2D-BN -> LReLU   [28x28 -> 14x14]
  - ConvStem 2: Conv 3x3 stride=2 (32 -> 96) -> 2D-BN -> LReLU   [14x14 -> 7x7 = 49 tokens x 96 ch]
  - 3x Residual MLP-Mixer Blocks (Token-Mixing 49->96->49 + Channel-Mixing 96->192->96, LayerNorm + Dropout)
  - Multi-Scale Pooling Head: GlobalAvg(96) + GlobalMax(96) + 2x2 Spatial Quadrant Avg(384) -> 576-D
  - Classifier: FC(576 -> 256) -> BN -> LReLU -> Drop(0.30) -> FC(256 -> 10)

Evaluated on Fold-0 (48,000 train / 12,000 val, SEED=42) using FINAL EMA weights + 5-View Shift-TTA.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import SEED, compute_logloss, resolve_data_dir, softmax


class Conv2DStridedNHWC:
    """Fast Pure-NumPy kxk strided Conv2D in NHWC layout using k*k contiguous slices."""

    def __init__(self, c_in: int, c_out: int, ksize: int, stride: int, rng: np.random.Generator):
        self.c_in, self.c_out, self.k, self.s = c_in, c_out, ksize, stride
        self.pad = ksize // 2
        std = np.sqrt(2.0 / (c_in * ksize * ksize))
        self.W = rng.normal(0.0, std, size=(ksize * ksize * c_in, c_out)).astype(np.float32)
        self.b = np.zeros((1, c_out), dtype=np.float32)
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        n, h, w, c = X.shape
        ho = (h + 2 * self.pad - self.k) // self.s + 1
        wo = (w + 2 * self.pad - self.k) // self.s + 1
        xp = np.pad(X, ((0, 0), (self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode="constant")
        col = np.empty((n, ho, wo, self.k * self.k, c), dtype=X.dtype)
        idx = 0
        for kh in range(self.k):
            for kw in range(self.k):
                col[:, :, :, idx, :] = xp[:, kh : kh + ho * self.s : self.s, kw : kw + wo * self.s : self.s, :]
                idx += 1
        col2d = col.reshape(n * ho * wo, self.k * self.k * c)
        out = (col2d @ self.W + self.b).reshape(n, ho, wo, self.c_out)
        self.cache = (col2d, n, h, w, ho, wo, c)
        return out

    def backward(self, dOut: np.ndarray):
        col2d, n, h, w, ho, wo, c = self.cache
        df = dOut.reshape(n * ho * wo, self.c_out)
        dW = col2d.T @ df
        db = np.sum(df, axis=0, keepdims=True)
        dc = (df @ self.W.T).reshape(n, ho, wo, self.k * self.k, c)
        dxp = np.zeros((n, h + 2 * self.pad, w + 2 * self.pad, c), dtype=dOut.dtype)
        idx = 0
        for kh in range(self.k):
            for kw in range(self.k):
                dxp[:, kh : kh + ho * self.s : self.s, kw : kw + wo * self.s : self.s, :] += dc[:, :, :, idx, :]
                idx += 1
        return dxp[:, self.pad : self.pad + h, self.pad : self.pad + w, :], dW, db


class FastBN2D:
    """Fast 2D-reshaped BatchNorm for NHWC or 2D tensors."""

    def __init__(self, c: int):
        self.c = c
        self.gamma = np.ones((1, c), dtype=np.float32)
        self.beta = np.zeros((1, c), dtype=np.float32)
        self.rm = np.zeros((1, c), dtype=np.float32)
        self.rv = np.ones((1, c), dtype=np.float32)
        self.cache = None

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        orig_shape = X.shape
        x2 = X.reshape(-1, self.c)
        if training:
            mu = x2.mean(axis=0, keepdims=True)
            diff = x2 - mu
            var = np.mean(diff * diff, axis=0, keepdims=True)
            self.rm = 0.9 * self.rm + 0.1 * mu
            self.rv = 0.9 * self.rv + 0.1 * var
        else:
            diff = x2 - self.rm
            var = self.rv
        inv_s = 1.0 / np.sqrt(var + 1e-5)
        xn = diff * inv_s
        self.cache = (xn, inv_s, orig_shape)
        return (self.gamma * xn + self.beta).reshape(orig_shape)

    def backward(self, dOut: np.ndarray):
        xn, inv_s, orig_shape = self.cache
        d2 = dOut.reshape(-1, self.c)
        dg = np.sum(d2 * xn, axis=0, keepdims=True)
        db = np.sum(d2, axis=0, keepdims=True)
        dzn = d2 * self.gamma
        dx2 = inv_s * (dzn - dzn.mean(axis=0, keepdims=True) - xn * np.mean(dzn * xn, axis=0, keepdims=True))
        return dx2.reshape(orig_shape), dg, db


class LayerNormLast:
    """Exact LayerNorm over the last dimension C for (N, T, C) token tensors."""

    def __init__(self, c: int):
        self.c = c
        self.gamma = np.ones((1, 1, c), dtype=np.float32)
        self.beta = np.zeros((1, 1, c), dtype=np.float32)
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        mu = X.mean(axis=-1, keepdims=True)
        diff = X - mu
        var = np.mean(diff * diff, axis=-1, keepdims=True)
        inv_s = 1.0 / np.sqrt(var + 1e-5)
        xn = diff * inv_s
        self.cache = (xn, inv_s)
        return self.gamma * xn + self.beta

    def backward(self, dOut: np.ndarray):
        xn, inv_s = self.cache
        dg = np.sum(dOut * xn, axis=(0, 1), keepdims=True)
        db = np.sum(dOut, axis=(0, 1), keepdims=True)
        dzn = dOut * self.gamma
        dx = inv_s * (dzn - dzn.mean(axis=-1, keepdims=True) - xn * np.mean(dzn * xn, axis=-1, keepdims=True))
        return dx, dg, db


class MixerBlock:
    """Tolstikhin et al. (NeurIPS 2021) MLP-Mixer Block: Token-Mixing MLP + Channel-Mixing MLP with Residual Skips."""

    def __init__(self, n_tokens: int, c_dim: int, token_hidden: int, chan_hidden: int, drop: float, rng: np.random.Generator, prefix: str):
        self.T, self.C, self.drop, self.rng, self.p = n_tokens, c_dim, drop, rng, prefix
        self.ln1 = LayerNormLast(c_dim)
        self.Wt1 = rng.normal(0.0, np.sqrt(2.0 / n_tokens), size=(n_tokens, token_hidden)).astype(np.float32)
        self.bt1 = np.zeros((1, token_hidden), dtype=np.float32)
        self.Wt2 = rng.normal(0.0, np.sqrt(1.0 / token_hidden) * 0.5, size=(token_hidden, n_tokens)).astype(np.float32)
        self.bt2 = np.zeros((1, n_tokens), dtype=np.float32)

        self.ln2 = LayerNormLast(c_dim)
        self.Wc1 = rng.normal(0.0, np.sqrt(2.0 / c_dim), size=(c_dim, chan_hidden)).astype(np.float32)
        self.bc1 = np.zeros((1, chan_hidden), dtype=np.float32)
        self.Wc2 = rng.normal(0.0, np.sqrt(1.0 / chan_hidden) * 0.5, size=(chan_hidden, c_dim)).astype(np.float32)
        self.bc2 = np.zeros((1, c_dim), dtype=np.float32)
        self.cache = None

    def param_items(self):
        p = self.p
        return [
            (f"{p}_ln1g", self.ln1.gamma), (f"{p}_ln1b", self.ln1.beta),
            (f"{p}_Wt1", self.Wt1), (f"{p}_bt1", self.bt1), (f"{p}_Wt2", self.Wt2), (f"{p}_bt2", self.bt2),
            (f"{p}_ln2g", self.ln2.gamma), (f"{p}_ln2b", self.ln2.beta),
            (f"{p}_Wc1", self.Wc1), (f"{p}_bc1", self.bc1), (f"{p}_Wc2", self.Wc2), (f"{p}_bc2", self.bc2),
        ]

    @staticmethod
    def _gelu(z):
        # Fast smooth SiLU (x * sigmoid(x)) — exact derivative, great for Mixer!
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return z * s

    @staticmethod
    def _gelu_b(z):
        s = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return (s * (1.0 + z * (1.0 - s))).astype(np.float32)

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        # X: (N, T, C)
        n = X.shape[0]
        # 1) Token Mixing
        u = self.ln1.forward(X)  # (N, T, C)
        ut = u.transpose(0, 2, 1).reshape(n * self.C, self.T)  # (N*C, T)
        zt1 = ut @ self.Wt1 + self.bt1
        at1 = self._gelu(zt1)
        if training and self.drop > 0.0:
            mt1 = (self.rng.random(at1.shape) >= self.drop).astype(np.float32) / (1.0 - self.drop)
            at1 = at1 * mt1
        else:
            mt1 = None
        yt = (at1 @ self.Wt2 + self.bt2).reshape(n, self.C, self.T).transpose(0, 2, 1)
        X1 = X + yt

        # 2) Channel Mixing
        v = self.ln2.forward(X1)
        vf = v.reshape(n * self.T, self.C)
        zc1 = vf @ self.Wc1 + self.bc1
        ac1 = self._gelu(zc1)
        if training and self.drop > 0.0:
            mc1 = (self.rng.random(ac1.shape) >= self.drop).astype(np.float32) / (1.0 - self.drop)
            ac1 = ac1 * mc1
        else:
            mc1 = None
        yc = (ac1 @ self.Wc2 + self.bc2).reshape(n, self.T, self.C)
        X2 = X1 + yc

        self.cache = (ut, zt1, at1, mt1, vf, zc1, ac1, mc1, n)
        return X2

    def backward(self, dX2: np.ndarray, grads: dict) -> np.ndarray:
        ut, zt1, at1, mt1, vf, zc1, ac1, mc1, n = self.cache
        p = self.p

        # Channel Mixing backward
        dyc = dX2.reshape(n * self.T, self.C)
        grads[f"{p}_Wc2"] = ac1.T @ dyc
        grads[f"{p}_bc2"] = np.sum(dyc, axis=0, keepdims=True)
        dac1 = dyc @ self.Wc2.T
        if mt1 is not None:
            dac1 = dac1 * mc1
        dzc1 = dac1 * self._gelu_b(zc1)
        grads[f"{p}_Wc1"] = vf.T @ dzc1
        grads[f"{p}_bc1"] = np.sum(dzc1, axis=0, keepdims=True)
        dv = (dzc1 @ self.Wc1.T).reshape(n, self.T, self.C)
        dX1_branch, grads[f"{p}_ln2g"], grads[f"{p}_ln2b"] = self.ln2.backward(dv)
        dX1 = dX2 + dX1_branch

        # Token Mixing backward
        dyt = dX1.transpose(0, 2, 1).reshape(n * self.C, self.T)
        grads[f"{p}_Wt2"] = at1.T @ dyt
        grads[f"{p}_bt2"] = np.sum(dyt, axis=0, keepdims=True)
        dat1 = dyt @ self.Wt2.T
        if mt1 is not None:
            dat1 = dat1 * mt1
        dzt1 = dat1 * self._gelu_b(zt1)
        grads[f"{p}_Wt1"] = ut.T @ dzt1
        grads[f"{p}_bt1"] = np.sum(dzt1, axis=0, keepdims=True)
        du = (dzt1 @ self.Wt1.T).reshape(n, self.C, self.T).transpose(0, 2, 1)
        dX_branch, grads[f"{p}_ln1g"], grads[f"{p}_ln1b"] = self.ln1.backward(du)
        return dX1 + dX_branch


class NumPyConvMixerMLP:
    """Conv-Stem (5x5 s=2 -> 3x3 s=2) + 3x Residual MLP-Mixer Blocks + Multi-Scale Pool Head."""

    def __init__(self, c1: int = 32, c2: int = 96, n_blocks: int = 3, fc_dim: int = 256, wd: float = 4e-4, ls: float = 0.05, ema_decay: float = 0.993, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.c2, self.wd, self.ls, self.ema_decay = c2, wd, ls, ema_decay

        self.conv1 = Conv2DStridedNHWC(1, c1, ksize=5, stride=2, rng=self.rng)
        self.bn1 = FastBN2D(c1)
        self.conv2 = Conv2DStridedNHWC(c1, c2, ksize=3, stride=2, rng=self.rng)
        self.bn2 = FastBN2D(c2)

        self.blocks = [
            MixerBlock(49, c2, token_hidden=96, chan_hidden=c2 * 2, drop=0.15, rng=self.rng, prefix=f"mb{i}")
            for i in range(n_blocks)
        ]
        self.ln_head = LayerNormLast(c2)

        # Head features: GlobalAvg(c2) + GlobalMax(c2) + 2x2 Quadrant Avg(4*c2) = 6*c2
        head_in = 6 * c2
        self.W_fc1 = self.rng.normal(0.0, np.sqrt(2.0 / head_in), size=(head_in, fc_dim)).astype(np.float32)
        self.b_fc1 = np.zeros((1, fc_dim), dtype=np.float32)
        self.bn_fc1 = FastBN2D(fc_dim)
        self.W_fc2 = self.rng.normal(0.0, np.sqrt(1.0 / fc_dim), size=(fc_dim, 10)).astype(np.float32)
        self.b_fc2 = np.zeros((1, 10), dtype=np.float32)

        self.m, self.v = {}, {}
        self.t = 0
        for k, arr in self._param_items():
            self.m[k], self.v[k] = np.zeros_like(arr), np.zeros_like(arr)
        self.ema_state = self.get_state()

    def _param_items(self):
        items = [
            ("c1_W", self.conv1.W), ("c1_b", self.conv1.b), ("b1_g", self.bn1.gamma), ("b1_b", self.bn1.beta),
            ("c2_W", self.conv2.W), ("c2_b", self.conv2.b), ("b2_g", self.bn2.gamma), ("b2_b", self.bn2.beta),
        ]
        for blk in self.blocks:
            items.extend(blk.param_items())
        items.extend([
            ("lnh_g", self.ln_head.gamma), ("lnh_b", self.ln_head.beta),
            ("fc1_W", self.W_fc1), ("fc1_b", self.b_fc1), ("bf1_g", self.bn_fc1.gamma), ("bf1_b", self.bn_fc1.beta),
            ("fc2_W", self.W_fc2), ("fc2_b", self.b_fc2),
        ])
        return items

    def _bn_items(self):
        return [
            ("b1_m", self.bn1.rm), ("b1_v", self.bn1.rv),
            ("b2_m", self.bn2.rm), ("b2_v", self.bn2.rv),
            ("bf1_m", self.bn_fc1.rm), ("bf1_v", self.bn_fc1.rv),
        ]

    def get_state(self):
        return {
            "params": {k: v.copy() for k, v in self._param_items()},
            "bn": {k: v.copy() for k, v in self._bn_items()},
        }

    def load_state(self, state):
        for k, arr in self._param_items():
            arr[...] = state["params"][k]
        for k, arr in self._bn_items():
            arr[...] = state["bn"][k]

    @staticmethod
    def _lrelu(z): return np.where(z > 0.0, z, 0.1 * z)
    @staticmethod
    def _lrelu_b(z): return np.where(z > 0.0, 1.0, 0.1).astype(np.float32)

    def forward(self, X: np.ndarray, training: bool = True):
        c = {}
        n = len(X)
        # Stem 1: 28x28 -> 14x14
        z1 = self.bn1.forward(self.conv1.forward(X), training)
        c["z1"] = z1
        a1 = self._lrelu(z1)
        # Stem 2: 14x14 -> 7x7
        z2 = self.bn2.forward(self.conv2.forward(a1), training)
        c["z2"] = z2
        tokens = self._lrelu(z2).reshape(n, 49, self.c2)

        for blk in self.blocks:
            tokens = blk.forward(tokens, training)

        tok_n = self.ln_head.forward(tokens)  # (N, 49, C)
        g_avg = tok_n.mean(axis=1)  # (N, C)
        max_idx = np.argmax(tok_n, axis=1)  # (N, C)
        g_max = np.take_along_axis(tok_n, max_idx[:, None, :], axis=1)[:, 0, :]
        grid = tok_n.reshape(n, 7, 7, self.c2)
        q00 = grid[:, 0:4, 0:4, :].mean(axis=(1, 2))
        q01 = grid[:, 0:4, 3:7, :].mean(axis=(1, 2))
        q10 = grid[:, 3:7, 0:4, :].mean(axis=(1, 2))
        q11 = grid[:, 3:7, 3:7, :].mean(axis=(1, 2))
        feat = np.hstack([g_avg, g_max, q00, q01, q10, q11])
        c["max_idx"], c["feat"] = max_idx, feat

        zf1 = self.bn_fc1.forward(feat @ self.W_fc1 + self.b_fc1, training)
        c["zf1"] = zf1
        af1 = self._lrelu(zf1)
        if training:
            c["mf1"] = (self.rng.random(af1.shape) >= 0.30).astype(np.float32) / 0.70
            af1 = af1 * c["mf1"]
        c["af1"] = af1

        logits = af1 @ self.W_fc2 + self.b_fc2
        c["logits"] = logits
        return logits, c

    def backward_and_step(self, c: dict, Y_target: np.ndarray, lr: float) -> float:
        n = len(Y_target)
        probs = softmax(c["logits"])
        loss = float(-np.sum(Y_target * np.log(np.clip(probs, 1e-8, 1.0))) / n)
        dLog = (probs - Y_target) / n

        grads = {}
        grads["fc2_W"] = c["af1"].T @ dLog
        grads["fc2_b"] = np.sum(dLog, axis=0, keepdims=True)
        daf1 = (dLog @ self.W_fc2.T) * c["mf1"]
        dzf1, grads["bf1_g"], grads["bf1_b"] = self.bn_fc1.backward(daf1 * self._lrelu_b(c["zf1"]))
        grads["fc1_W"] = c["feat"].T @ dzf1
        grads["fc1_b"] = np.sum(dzf1, axis=0, keepdims=True)
        dfeat = dzf1 @ self.W_fc1.T

        C = self.c2
        dg_avg = dfeat[:, 0:C]
        dg_max = dfeat[:, C : 2 * C]
        dq00, dq01, dq10, dq11 = dfeat[:, 2 * C : 3 * C], dfeat[:, 3 * C : 4 * C], dfeat[:, 4 * C : 5 * C], dfeat[:, 5 * C : 6 * C]

        dtok_n = np.broadcast_to((dg_avg / 49.0)[:, None, :], (n, 49, C)).copy()
        np.put_along_axis(dtok_n, c["max_idx"][:, None, :], np.take_along_axis(dtok_n, c["max_idx"][:, None, :], axis=1) + dg_max[:, None, :], axis=1)
        dgrid = dtok_n.reshape(n, 7, 7, C)
        dgrid[:, 0:4, 0:4, :] += dq00[:, None, None, :] / 16.0
        dgrid[:, 0:4, 3:7, :] += dq01[:, None, None, :] / 16.0
        dgrid[:, 3:7, 0:4, :] += dq10[:, None, None, :] / 16.0
        dgrid[:, 3:7, 3:7, :] += dq11[:, None, None, :] / 16.0

        dtok, grads["lnh_g"], grads["lnh_b"] = self.ln_head.backward(dgrid.reshape(n, 49, C))
        for blk in reversed(self.blocks):
            dtok = blk.backward(dtok, grads)

        dz2, grads["b2_g"], grads["b2_b"] = self.bn2.backward(dtok.reshape(n, 7, 7, C) * self._lrelu_b(c["z2"]))
        da1, grads["c2_W"], grads["c2_b"] = self.conv2.backward(dz2)
        dz1, grads["b1_g"], grads["b1_b"] = self.bn1.backward(da1 * self._lrelu_b(c["z1"]))
        _, grads["c1_W"], grads["c1_b"] = self.conv1.backward(dz1)

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        for name, arr in self._param_items():
            g = grads[name]
            self.m[name] = b1 * self.m[name] + (1.0 - b1) * g
            self.v[name] = b2 * self.v[name] + (1.0 - b2) * (g * g)
            mh, vh = self.m[name] / bc1, self.v[name] / bc2
            is_w = name.endswith("_W") or "_W" in name
            wd = self.wd * arr if is_w else 0.0
            arr -= lr * (mh / (np.sqrt(vh) + eps) + wd)
            self.ema_state["params"][name] = self.ema_decay * self.ema_state["params"][name] + (1.0 - self.ema_decay) * arr
        for name, arr in self._bn_items():
            self.ema_state["bn"][name] = self.ema_decay * self.ema_state["bn"][name] + (1.0 - self.ema_decay) * arr
        return loss

    def make_targets(self, y_int: np.ndarray) -> np.ndarray:
        y_s = np.full((len(y_int), 10), self.ls / 10, dtype=np.float32)
        y_s[np.arange(len(y_int)), y_int] += 1.0 - self.ls
        return y_s

    def predict_proba(self, X: np.ndarray, batch_size: int = 512, use_ema: bool = True) -> np.ndarray:
        if use_ema:
            cur = self.get_state()
            self.load_state(self.ema_state)
        out = np.vstack([softmax(self.forward(X[i : i + batch_size], training=False)[0]) for i in range(0, len(X), batch_size)])
        if use_ema:
            self.load_state(cur)
        return out


def augment_raw_batch(imgs: np.ndarray, rng: np.random.Generator, max_shift: int = 2, erase_prob: float = 0.5) -> np.ndarray:
    out = imgs.copy()
    n = len(out)
    dys = rng.integers(-max_shift, max_shift + 1, size=n)
    dxs = rng.integers(-max_shift, max_shift + 1, size=n)
    shifted = np.zeros_like(out)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            m = (dys == dy) & (dxs == dx)
            if not np.any(m):
                continue
            r0, r1 = max(0, dy), min(28, 28 + dy)
            c0, c1 = max(0, dx), min(28, 28 + dx)
            sr0, sr1 = max(0, -dy), min(28, 28 - dy)
            sc0, sc1 = max(0, -dx), min(28, 28 - dx)
            shifted[m, r0:r1, c0:c1] = out[m, sr0:sr1, sc0:sc1]
    out = shifted
    if erase_prob > 0.0:
        idxs = np.where(rng.random(n) < erase_prob)[0]
        if len(idxs) > 0:
            hs = rng.integers(4, 10, size=len(idxs))
            ws = rng.integers(4, 10, size=len(idxs))
            for k, i_img in enumerate(idxs):
                r0 = int(rng.integers(0, 28 - hs[k] + 1))
                c0 = int(rng.integers(0, 28 - ws[k] + 1))
                out[i_img, r0 : r0 + hs[k], c0 : c0 + ws[k]] = 0.0
    return out


def shift_int_2d(imgs: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(imgs)
    r0, r1 = max(0, dy), min(28, 28 + dy)
    c0, c1 = max(0, dx), min(28, 28 + dx)
    sr0, sr1 = max(0, -dy), min(28, 28 - dy)
    sc0, sc1 = max(0, -dx), min(28, 28 - dx)
    out[:, r0:r1, c0:c1] = imgs[:, sr0:sr1, sc0:sc1]
    return out


def verify_gradients():
    rng = np.random.default_rng(0)
    # 1. Conv2DStridedNHWC check
    X = rng.normal(0, 1, size=(2, 8, 8, 2)).astype(np.float64)
    conv = Conv2DStridedNHWC(2, 3, ksize=5, stride=2, rng=rng)
    conv.W, conv.b = conv.W.astype(np.float64), conv.b.astype(np.float64)
    g_out = rng.normal(0, 1, size=conv.forward(X).shape)
    _, dW, _ = conv.backward(g_out)
    eps, max_e = 1e-5, 0.0
    for _ in range(5):
        i, j = rng.integers(0, conv.W.shape[0]), rng.integers(0, conv.W.shape[1])
        o = conv.W[i, j]
        conv.W[i, j] = o + eps; l1 = np.sum(conv.forward(X) * g_out)
        conv.W[i, j] = o - eps; l2 = np.sum(conv.forward(X) * g_out)
        conv.W[i, j] = o
        num = (l1 - l2) / (2 * eps)
        max_e = max(max_e, abs(num - dW[i, j]) / (abs(num) + abs(dW[i, j]) + 1e-8))
    assert max_e < 1e-5
    # 2. MixerBlock check
    Xm = rng.normal(0, 1, size=(2, 9, 6)).astype(np.float64)
    mb = MixerBlock(9, 6, 8, 12, drop=0.0, rng=rng, prefix="t")
    for _, arr in mb.param_items():
        pass
    mb.ln1.gamma, mb.ln1.beta = mb.ln1.gamma.astype(np.float64), mb.ln1.beta.astype(np.float64)
    mb.ln2.gamma, mb.ln2.beta = mb.ln2.gamma.astype(np.float64), mb.ln2.beta.astype(np.float64)
    mb.Wt1, mb.bt1, mb.Wt2, mb.bt2 = mb.Wt1.astype(np.float64), mb.bt1.astype(np.float64), mb.Wt2.astype(np.float64), mb.bt2.astype(np.float64)
    mb.Wc1, mb.bc1, mb.Wc2, mb.bc2 = mb.Wc1.astype(np.float64), mb.bc1.astype(np.float64), mb.Wc2.astype(np.float64), mb.bc2.astype(np.float64)
    gm = rng.normal(0, 1, size=mb.forward(Xm, training=False).shape)
    grads = {}
    dXm = mb.backward(gm, grads)
    max_em = 0.0
    for _ in range(5):
        i, j = rng.integers(0, mb.Wt1.shape[0]), rng.integers(0, mb.Wt1.shape[1])
        o = mb.Wt1[i, j]
        mb.Wt1[i, j] = o + eps; l1 = np.sum(mb.forward(Xm, training=False) * gm)
        mb.Wt1[i, j] = o - eps; l2 = np.sum(mb.forward(Xm, training=False) * gm)
        mb.Wt1[i, j] = o
        num = (l1 - l2) / (2 * eps)
        max_em = max(max_em, abs(num - grads["t_Wt1"][i, j]) / (abs(num) + abs(grads["t_Wt1"][i, j]) + 1e-8))
    assert max_em < 1e-5
    print(f"[GRAD CHECK PASSED] Conv2DStrided={max_e:.2e} | MixerBlock={max_em:.2e}")


def main():
    verify_gradients()
    data_dir = resolve_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv")
    X_raw = (train_df.drop("label", axis=1).values.astype(np.float32) / 255.0).reshape(-1, 28, 28)
    y_raw = train_df["label"].values.astype(np.int64)

    idx_tr, idx_val = train_test_split(np.arange(len(y_raw)), test_size=0.20, random_state=SEED, stratify=y_raw)
    X_tr, y_tr = X_raw[idx_tr], y_raw[idx_tr]
    X_val, y_val = X_raw[idx_val], y_raw[idx_val]

    mean_tr, std_tr = float(X_tr.mean()), float(X_tr.std())
    def norm_nhwc(imgs):
        return ((imgs - mean_tr) / std_tr)[:, :, :, None].astype(np.float32)

    X_val_4d = norm_nhwc(X_val)

    model = NumPyConvMixerMLP(c1=32, c2=96, n_blocks=3, fc_dim=256, wd=4e-4, ls=0.05, ema_decay=0.993, seed=SEED)
    rng = np.random.default_rng(SEED)
    epochs, batch_size = 30, 256
    t0 = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        lr = 1.5e-4 + 0.5 * (2.5e-3 - 1.5e-4) * (1.0 + np.cos(np.pi * (ep - 1) / epochs))
        perm = rng.permutation(len(X_tr))
        ep_loss, nb = 0.0, 0
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i : i + batch_size]
            b_imgs = augment_raw_batch(X_tr[idx], rng, max_shift=2, erase_prob=0.5)
            bx = norm_nhwc(b_imgs)
            yt = model.make_targets(y_tr[idx])
            if rng.random() < 0.35:
                lam = float(rng.beta(0.2, 0.2))
                p2 = rng.permutation(len(idx))
                bx = lam * bx + (1.0 - lam) * bx[p2]
                yt = lam * yt + (1.0 - lam) * yt[p2]
            _, cache = model.forward(bx, training=True)
            ep_loss += model.backward_and_step(cache, yt, lr)
            nb += 1

        if ep in (1, 3, 5, 10, 15, 20, 25, 30):
            p_va = model.predict_proba(X_val_4d, use_ema=(ep >= 5))
            acc_va = accuracy_score(y_val, np.argmax(p_va, axis=1))
            ll_va = compute_logloss(y_val, p_va)
            print(f"[ConvMixer-MLP] Ep {ep:2d}/{epochs} (ep={time.time()-t_ep:4.1f}s | tot={time.time()-t0:6.1f}s) | Loss: {ep_loss/nb:.4f} | Val Acc (12k): {acc_va:.4f} | NLL: {ll_va:.4f}")
        else:
            print(f"[ConvMixer-MLP] Ep {ep:2d}/{epochs} (ep={time.time()-t_ep:4.1f}s | tot={time.time()-t0:6.1f}s) | Loss: {ep_loss/nb:.4f}")

    # Final EMA weights (ZERO early-stopping bias!) + 9-View Shift-TTA
    p_single = model.predict_proba(X_val_4d, use_ema=True)
    shifts_5 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    p_tta5 = 0.40 * p_single
    for dy, dx in shifts_5:
        p_tta5 += 0.15 * model.predict_proba(norm_nhwc(shift_int_2d(X_val, dy, dx)), use_ema=True)

    shifts_9 = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    p_tta9 = 0.28 * p_single
    for dy, dx in shifts_9:
        p_tta9 += 0.09 * model.predict_proba(norm_nhwc(shift_int_2d(X_val, dy, dx)), use_ema=True)

    print(f"\n=== FOLD-0 FINAL (12,000 VAL, ZERO EARLY-STOPPING BIAS) ===")
    print(f"ConvMixer-MLP (Single)    -> Val Acc: {accuracy_score(y_val, np.argmax(p_single, axis=1)):.4f} | NLL: {compute_logloss(y_val, p_single):.4f}")
    print(f"ConvMixer-MLP (5-ShiftTTA)-> Val Acc: {accuracy_score(y_val, np.argmax(p_tta5, axis=1)):.4f} | NLL: {compute_logloss(y_val, p_tta5):.4f}")
    print(f"ConvMixer-MLP (9-ShiftTTA)-> Val Acc: {accuracy_score(y_val, np.argmax(p_tta9, axis=1)):.4f} | NLL: {compute_logloss(y_val, p_tta9):.4f}")


if __name__ == "__main__":
    main()
