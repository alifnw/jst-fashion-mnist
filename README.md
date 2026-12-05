# JST Fashion-MNIST Competition (CIF65318 · FILKOM UB)

Implementasi **Jaringan Saraf Tiruan (JST) 100% dari nol dengan NumPy** untuk klasifikasi 10 kelas Fashion-MNIST yang telah mengalami pergeseran spasial (*zero-padded translation shift*) dan derau Gaussian ($\sigma \approx 12.21$).

> **Kepatuhan Aturan CIF65318:** Seluruh inti algoritma JST (`Perceptron`, `Adaline`, `LVQ1/LVQ2.1`, `ELM`, `ELM-LRF`, `MLP-Backpropagation`, `ResMLP-EMA`) serta ekstraksi fitur (`Gaussian Blur`, `Bilinear CoM Alignment`, `Sobel`, `HOG 4×4`, `LRF Orthogonal Conv`) ditulis murni dengan **NumPy**. `scikit-learn` hanya digunakan untuk `train_test_split`, `StandardScaler`, `MinMaxScaler`, `PCA`, `accuracy_score`, `confusion_matrix`, dan `f1_score`.

## Struktur Proyek

```text
jst-fashion-mnist/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                                  # train.csv, test.csv, sample_submission.csv (gitignored)
│   └── processed/                            # Artefak turunan opsional (gitignored)
├── docs/
│   └── EXPERIMENT_LOG.md                     # Log lengkap 54 kombinasi ablasi & riwayat submission
├── notebooks/
│   └── JST_Fashion_MNIST_Competition.ipynb   # Notebook Colab/Kaggle/Lokal end-to-end (+3 GIF inline)
├── scripts/
│   └── generate_exp52_submission.py          # Skrip reproduksibilitas mandiri untuk EXP-52
├── src/
│   ├── __init__.py
│   ├── config.py                             # Konstanta global (SEED=42) & deteksi path otomatis
│   ├── preprocessing.py                      # Denoising, alignment, Sobel, HOG 4x4 & ELM-LRF pure-NumPy
│   └── models.py                             # Implementasi kelas JST pure-NumPy
└── submissions/
    ├── submission_exp52_lrf_resmlp.csv       # Peringkat #1 Leaderboard (EXP-52, Val Acc: 0.9218)
    └── submission_exp54_grand_ens_b.csv      # Grand Diverse Ensemble (EXP-54, Val Acc: 0.9212)
```

## Ringkasan Hasil Utama (`90/10` Stratified Split, `SEED = 42`)

| Model / Experiment ID | Fitur | Val Accuracy | Val Macro-F1 | Val Log-Loss |
| :--- | :--- | :---: | :---: | :---: |
| `EXP-01` `Perceptron (Baseline)` | `Raw / 255` | `0.6537` | `0.6211` | — |
| `EXP-08` `Adaline LMS` | `StandardScaler(Sobel)` | `0.8053` | `0.8017` | — |
| `EXP-13` `LVQ1 (25 protos/cls)` | `PCA-80 (Aligned)` | `0.8002` | `0.7954` | — |
| `EXP-47` `ELM 5-Seed Bagged Ens (H=6000)` | `Blur+HOG (2080)` | `0.8980` | `0.8971` | `0.7480` |
| `EXP-49` `ResMLP-A (LeakyReLU, Mixup+EMA, Shift-TTA)` | `Blur+HOG (2080)` | `0.9165` | `0.9165` | `0.2845` |
| **`EXP-52` `LRF-ResMLP 512-Res (Mixup+EMA)`** | **`LRF+HOG (5216)`** | **`0.9218`** | **`0.9218`** | `0.2899` |
| `EXP-53` `Grand Ens-A (ResMLP-A+B + LRF-MLP)` | `Multi-View HOG+LRF` | `0.9198` | `0.9198` | **`0.2702`** |
| `EXP-54` `Grand Ens-B (Full 6-Model Diverse)` | `HOG+LRF+Sobel` | `0.9212` | `0.9210` | `0.3091` |

Lihat rincian lengkap seluruh 54 eksperimen dan riwayat submission di [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).

## Cara Menjalankan

1. **Instalasi dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Siapkan dataset:** letakkan `train.csv`, `test.csv`, dan `sample_submission.csv` ke `data/raw/`.
3. **Mereproduksi submission terbaik (`EXP-52`, `~6` menit):**
   ```bash
   python scripts/generate_exp52_submission.py
   ```
4. **Menjalankan notebook penuh (Lokal atau Google Colab):**
   Buka [notebooks/JST_Fashion_MNIST_Competition.ipynb](notebooks/JST_Fashion_MNIST_Competition.ipynb) lalu jalankan *Run All* (`SEED = 42`). Di Google Colab, cukup unggah notebook beserta `train.csv`, `test.csv`, dan `sample_submission.csv` ke `/content/`.
