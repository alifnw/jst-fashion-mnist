"""
Track 2 Research Experiment (Optimized NHWC): Pure-NumPy 2D Residual CNN
Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
[DEKLARASI PENGGUNAAN AI - CIF65318]: Implementasi arsitektur eksperimental pure-NumPy
(`Conv2D3x3NHWC`, `BatchNorm2DNHWC`, `MaxPool2x2NHWC`, `NumPyResCNN`, forward/backward/AdamW+EMA)
disusun dengan bantuan AI Generatif dan diverifikasi oleh tim.
- Memory layout: NHWC (N, H, W, C) with contiguous 9-slice im2col / col2im + OpenBLAS SGEMM (~5x faster than NCHW transpose)
- Architecture (trained directly on RAW unblurred 28x28 images):
    Block 1 (28x28): Conv3x3(1->24)  -> BN -> LReLU -> MaxPool2x2 -> (14x14, 24)
    Block 2 (14x14): Conv3x3(24->48) -> BN -> LReLU -> MaxPool2x2 -> (7x7, 48) -> SpatialDrop(0.10)
    Block 3 (7x7):   Conv3x3(48->96) -> BN -> LReLU -> [ResBlock: Conv3x3(96->96)->BN + Skip] -> LReLU
                     -> SpatialDrop(0.15) -> MaxPool2x2(pad 8x8 -> 4x4, 96) + GlobalAvgPool(96) -> 1632-D
    Head:            FC(1632->256) -> BN -> LReLU -> Drop(0.30) -> FC(256->10)
- Regularization: Shift (±2 px), Random Erasing (Zhong et al. 2020), Mixup (Zhang et al. 2018), AdamW, Cosine LR, EMA
- Evaluated cleanly on Fold 0 (48,000 train / 12,000 val, SEED=42) using FINAL EMA weights + 5-View Shift-TTA.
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


class Conv2D3x3NHWC:
    """Fast Pure-NumPy 3x3 stride=1 pad=1 Conv2D in NHWC layout using 9 contiguous slices."""

    def __init__(self, c_in: int, c_out: int, rng: np.random.Generator, scale: float = 1.0):
        self.c_in, self.c_out = c_in, c_out
        std = np.sqrt(2.0 / (c_in * 9)) * scale
        self.W = rng.normal(0.0, std, size=(9 * c_in, c_out)).astype(np.float32)
        self.b = np.zeros((1, c_out), dtype=np.float32)
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        n, h, w, c = X.shape
        x_pad = np.pad(X, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
        col = np.empty((n, h, w, 9, c), dtype=X.dtype)
        idx = 0
        for kh in range(3):
            for kw in range(3):
                col[:, :, :, idx, :] = x_pad[:, kh : kh + h, kw : kw + w, :]
                idx += 1
        col2d = col.reshape(n * h * w, 9 * c)
        out = (col2d @ self.W + self.b).reshape(n, h, w, self.c_out)
        self.cache = (col2d, n, h, w, c)
        return out

    def backward(self, dOut: np.ndarray):
        col2d, n, h, w, c = self.cache
        d_flat = dOut.reshape(n * h * w, self.c_out)
        dW = col2d.T @ d_flat
        db = np.sum(d_flat, axis=0, keepdims=True)
        d_col = (d_flat @ self.W.T).reshape(n, h, w, 9, c)
        dX_pad = np.zeros((n, h + 2, w + 2, c), dtype=dOut.dtype)
        idx = 0
        for kh in range(3):
            for kw in range(3):
                dX_pad[:, kh : kh + h, kw : kw + w, :] += d_col[:, :, :, idx, :]
                idx += 1
        return dX_pad[:, 1 : h + 1, 1 : w + 1, :], dW, db


class BatchNorm2DNHWC:
    def __init__(self, c: int):
        self.gamma = np.ones((1, 1, 1, c), dtype=np.float32)
        self.beta = np.zeros((1, 1, 1, c), dtype=np.float32)
        self.running_mean = np.zeros((1, 1, 1, c), dtype=np.float32)
        self.running_var = np.ones((1, 1, 1, c), dtype=np.float32)
        self.cache = None

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            mu = np.mean(X, axis=(0, 1, 2), keepdims=True)
            var = np.var(X, axis=(0, 1, 2), keepdims=True)
            self.running_mean = 0.9 * self.running_mean + 0.1 * mu
            self.running_var = 0.9 * self.running_var + 0.1 * var
        else:
            mu, var = self.running_mean, self.running_var
        inv_std = 1.0 / np.sqrt(var + 1e-5)
        xn = (X - mu) * inv_std
        self.cache = (xn, inv_std)
        return self.gamma * xn + self.beta

    def backward(self, dOut: np.ndarray):
        xn, inv_std = self.cache
        m = dOut.shape[0] * dOut.shape[1] * dOut.shape[2]
        dg = np.sum(dOut * xn, axis=(0, 1, 2), keepdims=True)
        db = np.sum(dOut, axis=(0, 1, 2), keepdims=True)
        dxn = dOut * self.gamma
        dX = (1.0 / m) * inv_std * (
            m * dxn - np.sum(dxn, axis=(0, 1, 2), keepdims=True) - xn * np.sum(dxn * xn, axis=(0, 1, 2), keepdims=True)
        )
        return dX, dg, db


class MaxPool2x2NHWC:
    def __init__(self):
        self.cache = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        n, h, w, c = X.shape
        xr = X.reshape(n, h // 2, 2, w // 2, 2, c).transpose(0, 1, 3, 5, 2, 4).reshape(n, h // 2, w // 2, c, 4)
        idx = np.argmax(xr, axis=-1)
        out = np.take_along_axis(xr, idx[..., None], axis=-1)[..., 0]
        self.cache = (idx, n, h, w, c)
        return out

    def backward(self, dOut: np.ndarray) -> np.ndarray:
        idx, n, h, w, c = self.cache
        dx_r = np.zeros((n, h // 2, w // 2, c, 4), dtype=dOut.dtype)
        np.put_along_axis(dx_r, idx[..., None], dOut[..., None], axis=-1)
        return dx_r.reshape(n, h // 2, w // 2, c, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(n, h, w, c)


class NumPyResCNN:
    """Fast NHWC Pure-NumPy Residual 2D CNN."""

    def __init__(self, c1: int = 24, c2: int = 48, c3: int = 96, fc_dim: int = 256, wd: float = 3e-4, ls: float = 0.05, ema_decay: float = 0.993, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.c3 = c3
        self.wd, self.ls, self.ema_decay = wd, ls, ema_decay

        self.conv1, self.bn1 = Conv2D3x3NHWC(1, c1, self.rng), BatchNorm2DNHWC(c1)
        self.pool1 = MaxPool2x2NHWC()

        self.conv2, self.bn2 = Conv2D3x3NHWC(c1, c2, self.rng), BatchNorm2DNHWC(c2)
        self.pool2 = MaxPool2x2NHWC()

        self.conv3, self.bn3 = Conv2D3x3NHWC(c2, c3, self.rng), BatchNorm2DNHWC(c3)
        self.conv4, self.bn4 = Conv2D3x3NHWC(c3, c3, self.rng, scale=0.5), BatchNorm2DNHWC(c3)
        self.pool3 = MaxPool2x2NHWC()

        flat_dim = c3 * 16 + c3  # 4x4 MaxPool + 7x7 GlobalAvgPool
        self.W_fc1 = self.rng.normal(0.0, np.sqrt(2.0 / flat_dim), size=(flat_dim, fc_dim)).astype(np.float32)
        self.b_fc1 = np.zeros((1, fc_dim), dtype=np.float32)
        self.g_fc1 = np.ones((1, fc_dim), dtype=np.float32)
        self.bt_fc1 = np.zeros((1, fc_dim), dtype=np.float32)
        self.rm_fc1 = np.zeros((1, fc_dim), dtype=np.float32)
        self.rv_fc1 = np.ones((1, fc_dim), dtype=np.float32)

        self.W_fc2 = self.rng.normal(0.0, np.sqrt(1.0 / fc_dim), size=(fc_dim, 10)).astype(np.float32)
        self.b_fc2 = np.zeros((1, 10), dtype=np.float32)

        self.m, self.v = {}, {}
        self.t = 0
        for name, arr in self._param_items():
            self.m[name], self.v[name] = np.zeros_like(arr), np.zeros_like(arr)
        self.ema_state = self.get_state()

    def _param_items(self):
        return [
            ("c1_W", self.conv1.W), ("c1_b", self.conv1.b), ("b1_g", self.bn1.gamma), ("b1_b", self.bn1.beta),
            ("c2_W", self.conv2.W), ("c2_b", self.conv2.b), ("b2_g", self.bn2.gamma), ("b2_b", self.bn2.beta),
            ("c3_W", self.conv3.W), ("c3_b", self.conv3.b), ("b3_g", self.bn3.gamma), ("b3_b", self.bn3.beta),
            ("c4_W", self.conv4.W), ("c4_b", self.conv4.b), ("b4_g", self.bn4.gamma), ("b4_b", self.bn4.beta),
            ("fc1_W", self.W_fc1), ("fc1_b", self.b_fc1), ("fc1_g", self.g_fc1), ("fc1_bt", self.bt_fc1),
            ("fc2_W", self.W_fc2), ("fc2_b", self.b_fc2),
        ]

    def _bn_items(self):
        return [
            ("b1_m", self.bn1.running_mean), ("b1_v", self.bn1.running_var),
            ("b2_m", self.bn2.running_mean), ("b2_v", self.bn2.running_var),
            ("b3_m", self.bn3.running_mean), ("b3_v", self.bn3.running_var),
            ("b4_m", self.bn4.running_mean), ("b4_v", self.bn4.running_var),
            ("fc1_m", self.rm_fc1), ("fc1_v", self.rv_fc1),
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
    def _lrelu(z):
        return np.where(z > 0.0, z, 0.1 * z)

    @staticmethod
    def _lrelu_b(z):
        return np.where(z > 0.0, 1.0, 0.1).astype(np.float32)

    def forward(self, X: np.ndarray, training: bool = True):
        c = {}
        # Block 1: 28x28 -> 14x14
        z1 = self.bn1.forward(self.conv1.forward(X), training)
        c["z1"] = z1
        p1 = self.pool1.forward(self._lrelu(z1))

        # Block 2: 14x14 -> 7x7
        z2 = self.bn2.forward(self.conv2.forward(p1), training)
        c["z2"] = z2
        p2 = self.pool2.forward(self._lrelu(z2))
        if training:
            c["m2"] = (self.rng.random((p2.shape[0], 1, 1, p2.shape[3])) >= 0.10).astype(np.float32) / 0.90
            p2 = p2 * c["m2"]

        # Block 3: 7x7 Conv + Residual Conv
        z3 = self.bn3.forward(self.conv3.forward(p2), training)
        c["z3"] = z3
        a3 = self._lrelu(z3)
        z4 = self.bn4.forward(self.conv4.forward(a3), training)
        res_sum = z4 + a3
        c["res_sum"] = res_sum
        a4 = self._lrelu(res_sum)
        if training:
            c["m4"] = (self.rng.random((a4.shape[0], 1, 1, a4.shape[3])) >= 0.15).astype(np.float32) / 0.85
            a4 = a4 * c["m4"]

        # Pool: 4x4 MaxPool (pad 8x8) + GlobalAvgPool
        a4_pad = np.pad(a4, ((0, 0), (0, 1), (0, 1), (0, 0)), mode="constant")
        p3 = self.pool3.forward(a4_pad).reshape(len(X), -1)  # (N, 16*c3)
        gap = np.mean(a4, axis=(1, 2))  # (N, c3)
        flat = np.hstack([p3, gap])
        c["flat"] = flat

        # FC1 + BN + LReLU + Drop
        zf1 = flat @ self.W_fc1 + self.b_fc1
        if training:
            mu, var = np.mean(zf1, axis=0, keepdims=True), np.var(zf1, axis=0, keepdims=True)
            self.rm_fc1 = 0.9 * self.rm_fc1 + 0.1 * mu
            self.rv_fc1 = 0.9 * self.rv_fc1 + 0.1 * var
        else:
            mu, var = self.rm_fc1, self.rv_fc1
        inv_s = 1.0 / np.sqrt(var + 1e-5)
        zn = (zf1 - mu) * inv_s
        bnf1 = self.g_fc1 * zn + self.bt_fc1
        c["zn_fc1"], c["is_fc1"], c["bnf1"] = zn, inv_s, bnf1
        af1 = self._lrelu(bnf1)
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

        dbnf1 = daf1 * self._lrelu_b(c["bnf1"])
        zn, inv_s = c["zn_fc1"], c["is_fc1"]
        grads["fc1_g"] = np.sum(dbnf1 * zn, axis=0, keepdims=True)
        grads["fc1_bt"] = np.sum(dbnf1, axis=0, keepdims=True)
        dzn = dbnf1 * self.g_fc1
        dzf1 = (1.0 / n) * inv_s * (n * dzn - np.sum(dzn, axis=0, keepdims=True) - zn * np.sum(dzn * zn, axis=0, keepdims=True))
        grads["fc1_W"] = c["flat"].T @ dzf1
        grads["fc1_b"] = np.sum(dzf1, axis=0, keepdims=True)
        dflat = dzf1 @ self.W_fc1.T

        split = 16 * self.c3
        dp3 = dflat[:, :split].reshape(n, 4, 4, self.c3)
        dgap = dflat[:, split:]
        da4_pad = self.pool3.backward(dp3)
        da4 = da4_pad[:, :7, :7, :] + (dgap[:, None, None, :] / 49.0)
        da4 = da4 * c["m4"]

        d_res = da4 * self._lrelu_b(c["res_sum"])
        dz4, grads["b4_g"], grads["b4_b"] = self.bn4.backward(d_res)
        da3_branch, grads["c4_W"], grads["c4_b"] = self.conv4.backward(dz4)
        da3 = d_res + da3_branch

        dz3, grads["b3_g"], grads["b3_b"] = self.bn3.backward(da3 * self._lrelu_b(c["z3"]))
        dp2, grads["c3_W"], grads["c3_b"] = self.conv3.backward(dz3)

        dp2 = dp2 * c["m2"]
        da2 = self.pool2.backward(dp2)
        dz2, grads["b2_g"], grads["b2_b"] = self.bn2.backward(da2 * self._lrelu_b(c["z2"]))
        dp1, grads["c2_W"], grads["c2_b"] = self.conv2.backward(dz2)

        da1 = self.pool1.backward(dp1)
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
            wd = self.wd * arr if name.endswith("_W") else 0.0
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


def grad_check_nhwc():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(2, 6, 6, 3)).astype(np.float64)
    conv = Conv2D3x3NHWC(3, 4, rng)
    conv.W, conv.b = conv.W.astype(np.float64), conv.b.astype(np.float64)
    out = conv.forward(X)
    g_out = rng.normal(0, 1, size=out.shape)
    dX, dW, _ = conv.backward(g_out)
    eps, max_err = 1e-5, 0.0
    for _ in range(5):
        i, j = rng.integers(0, conv.W.shape[0]), rng.integers(0, conv.W.shape[1])
        orig = conv.W[i, j]
        conv.W[i, j] = orig + eps
        l1 = np.sum(conv.forward(X) * g_out)
        conv.W[i, j] = orig - eps
        l2 = np.sum(conv.forward(X) * g_out)
        conv.W[i, j] = orig
        num = (l1 - l2) / (2 * eps)
        max_err = max(max_err, abs(num - dW[i, j]) / (abs(num) + abs(dW[i, j]) + 1e-8))
    assert max_err < 1e-5, f"Grad check failed: {max_err}"
    print(f"[GRAD CHECK PASSED] Conv2D3x3NHWC max rel err = {max_err:.2e}")


def main():
    grad_check_nhwc()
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

    model = NumPyResCNN(c1=24, c2=48, c3=96, fc_dim=256, wd=3e-4, ls=0.05, ema_decay=0.993, seed=SEED)
    rng = np.random.default_rng(SEED)
    epochs, batch_size = 22, 256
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

        if ep in (1, 2, 5, 10, 15, 20, 22):
            p_va = model.predict_proba(X_val_4d, use_ema=(ep >= 5))
            acc_va = accuracy_score(y_val, np.argmax(p_va, axis=1))
            ll_va = compute_logloss(y_val, p_va)
            print(f"[NHWC ResCNN] Ep {ep:2d}/{epochs} (ep={time.time()-t_ep:5.1f}s | tot={time.time()-t0:6.1f}s) | Loss: {ep_loss/nb:.4f} | Val Acc (12k): {acc_va:.4f} | NLL: {ll_va:.4f}")
        else:
            print(f"[NHWC ResCNN] Ep {ep:2d}/{epochs} (ep={time.time()-t_ep:5.1f}s | tot={time.time()-t0:6.1f}s) | Loss: {ep_loss/nb:.4f}")

    p_single = model.predict_proba(X_val_4d, use_ema=True)
    p_tta = 0.40 * p_single
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        p_tta += 0.15 * model.predict_proba(norm_nhwc(shift_int_2d(X_val, dy, dx)), use_ema=True)

    print(f"\n=== FOLD-0 FINAL (12,000 VAL, ZERO EARLY-STOPPING BIAS) ===")
    print(f"NHWC Pure-NumPy ResCNN (Single)   -> Val Acc: {accuracy_score(y_val, np.argmax(p_single, axis=1)):.4f} | NLL: {compute_logloss(y_val, p_single):.4f}")
    print(f"NHWC Pure-NumPy ResCNN (ShiftTTA) -> Val Acc: {accuracy_score(y_val, np.argmax(p_tta, axis=1)):.4f} | NLL: {compute_logloss(y_val, p_tta):.4f}")


if __name__ == "__main__":
    main()
