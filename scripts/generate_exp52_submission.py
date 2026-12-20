"""
Reproducible standalone script to train EXP-52 (LRF-ResMLP) and export submission CSV.

Team: 245150200111066_245150200111072_245150207111065 (Kaggle: 0111066_0111072_7111065)
  - Alif Negifta Wibawaputra (245150200111066)
  - Adidharma Dewabrata (245150200111072)
  - Neval Pradipta Harimurti (245150207111065)

[DEKLARASI PENGGUNAAN AI - CIF65318]:
Skrip ini memanggil implementasi inti JST (`NumPyResMLP` — inisialisasi bobot, forward pass,
Mixup loss, backpropagation gradien, AdamW, Weight EMA) dan ekstraktor fitur LRF/HOG dari
paket `src/` yang disusun dengan bantuan AI Generatif serta diverifikasi penuh oleh tim.
"""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import (
    SEED,
    NumPyResMLP,
    compute_logloss,
    extract_hog_numpy,
    lrf_extract,
    make_orthogonal_filters,
    preprocess_images,
    resolve_data_dir,
    resolve_output_dir,
)


def main():
    np.random.seed(SEED)
    data_dir = resolve_data_dir()
    out_dir = resolve_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv")

    x_raw = train_df.drop("label", axis=1).values.astype(np.float32)
    y_raw = train_df["label"].values.astype(np.int64)
    x_test_raw = test_df.values.astype(np.float32)

    imgs_all = preprocess_images(x_raw)
    imgs_test = preprocess_images(x_test_raw)

    idx_tr, idx_val = train_test_split(np.arange(len(y_raw)), test_size=0.10, random_state=SEED, stratify=y_raw)
    y_tr, y_val = y_raw[idx_tr], y_raw[idx_val]

    f3 = make_orthogonal_filters(3, 16, seed=SEED)
    f5 = make_orthogonal_filters(5, 24, seed=SEED + 59)

    x_tr_feat = np.hstack(
        [lrf_extract(imgs_all[idx_tr], f3, 3), lrf_extract(imgs_all[idx_tr], f5, 5), 0.60 * extract_hog_numpy(imgs_all[idx_tr])]
    ).astype(np.float32)
    x_val_feat = np.hstack(
        [lrf_extract(imgs_all[idx_val], f3, 3), lrf_extract(imgs_all[idx_val], f5, 5), 0.60 * extract_hog_numpy(imgs_all[idx_val])]
    ).astype(np.float32)
    x_test_feat = np.hstack(
        [lrf_extract(imgs_test, f3, 3), lrf_extract(imgs_test, f5, 5), 0.60 * extract_hog_numpy(imgs_test)]
    ).astype(np.float32)

    model = NumPyResMLP(
        in_dim=x_tr_feat.shape[1],
        width=512,
        bottleneck=256,
        activation="lrelu",
        drop_in=0.35,
        drop_res=0.30,
        drop_bot=0.20,
        weight_decay=4e-4,
        label_smoothing=0.05,
        ema_decay=0.992,
        seed=SEED + 202,
    )
    rng = np.random.default_rng(SEED + 202)
    best_acc, best_ep, best_state = 0.0, 0, None

    for ep in range(1, 36):
        lr = 1.5e-4 + 0.5 * (2.0e-3 - 1.5e-4) * (1.0 + np.cos(np.pi * (ep - 1) / 35))
        perm = rng.permutation(len(x_tr_feat))
        for i in range(0, len(x_tr_feat), 512):
            idx = perm[i : i + 512]
            bf, yt = x_tr_feat[idx], model.make_targets(y_tr[idx])
            if rng.random() < 0.5:
                lam = float(rng.beta(0.2, 0.2))
                p2 = rng.permutation(len(idx))
                bf = lam * bf + (1.0 - lam) * bf[p2]
                yt = lam * yt + (1.0 - lam) * yt[p2]
            model.backward_and_step(model.forward(bf, training=True)[1], yt, lr)

        use_ema = ep >= 5
        p_val = model.predict_proba(x_val_feat, use_ema=use_ema)
        acc_val = float(accuracy_score(y_val, np.argmax(p_val, axis=1)))
        if acc_val > best_acc:
            best_acc, best_ep = acc_val, ep
            best_state = (
                model.get_ema_state()
                if use_ema
                else {"ema_params": copy.deepcopy(model.params), "ema_bn": copy.deepcopy(model.bn_running)}
            )
        if ep in (1, 10, 20, 30, 35):
            print(f"[EXP-52] Ep {ep:2d}/35 ({time.time() - t_start:5.1f}s) | Val Acc: {acc_val:.4f} | Best: {best_acc:.4f} (ep {best_ep})")

    model.load_ema_state(best_state)
    p_val_best = model.predict_proba(x_val_feat, use_ema=True)
    print(f"Final Val Acc: {accuracy_score(y_val, np.argmax(p_val_best, axis=1)):.4f} | Val NLL: {compute_logloss(y_val, p_val_best):.4f}")

    preds = np.argmax(model.predict_proba(x_test_feat, use_ema=True), axis=1).astype(np.int64)
    sub = pd.DataFrame({"id": sample_sub["id"].values, "label": preds})
    out_path = out_dir / "submission_exp52_lrf_resmlp.csv"
    sub.to_csv(out_path, index=False)

    assert sub.shape == sample_sub.shape
    assert list(sub.columns) == ["id", "label"]
    assert np.array_equal(sub["id"].values, sample_sub["id"].values)
    assert sub["label"].isnull().sum() == 0
    print(f"Saved verified submission to {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
