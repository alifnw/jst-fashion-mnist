# JST Fashion-MNIST Competition (CIF65318 · FILKOM UB)

Implementasi algoritma **Jaringan Saraf Tiruan (JST) 100% dari nol dengan NumPy** untuk klasifikasi Fashion-MNIST yang telah mengalami pergeseran spasial (*zero-padded translation shift*) dan derau Gaussian.

## Struktur Direktori

```text
jst-fashion-mnist/
├── JST_Fashion_MNIST_Competition.ipynb   # Notebook utama (EDA forensik, 54 kombinasi ablasi, 3 GIF inline, analisis kausal)
├── submission.csv                        # Hasil prediksi Grand Ens-B (EXP-54, Val Acc: 0.9212)
├── submission_exp52.csv                  # Hasil prediksi LRF-ResMLP (EXP-52, Val Acc: 0.9218)
└── data/                                 # Tempatkan train.csv, test.csv, sample_submission.csv (di-ignore git)
```

## Ringkasan Model & Hasil Validasi (`90/10` Stratified Split, `SEED = 42`)

| ID | Keluarga | Konfigurasi | Fitur | Val Acc | Val Macro-F1 | Val Log-Loss |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `EXP-01` | `Perceptron` | Baseline (`lr=0.01`) | `Raw / 255` | `0.6537` | `0.6211` | — |
| `EXP-47` | `ELM` | `ELM 5-Seed Bagged Ens (H=6000)` | `Blur+HOG (2080)` | `0.8980` | `0.8971` | `0.7480` |
| `EXP-49` | `ResMLP` | `ResMLP-A 512-Res (LeakyReLU, Mixup+EMA, Shift-TTA)` | `Blur+HOG (2080)` | `0.9165` | `0.9165` | `0.2845` |
| **`EXP-52`** | **`LRF-ResMLP`** | **`LRF-ResMLP 512-Res (Mixup+EMA)`** | **`LRF+HOG (5216)`** | **`0.9218`** | **`0.9218`** | `0.2899` |
| `EXP-53` | `Hybrid-JST` | `Grand Ens-A (ResMLP-A+B + LRF-MLP)` | `Multi-View HOG+LRF` | `0.9198` | `0.9198` | **`0.2702`** |
| `EXP-54` | `Hybrid-JST` | `Grand Ens-B (Full 6-Model Diverse)` | `HOG+LRF+Sobel` | `0.9212` | `0.9210` | `0.3091` |

## Cara Menjalankan

1. Unduh dataset kompetisi (`train.csv`, `test.csv`, `sample_submission.csv`) dan letakkan ke dalam folder `data/` (atau unggah ke `/content/` bila menjalankan di Google Colab).
2. Buka [JST_Fashion_MNIST_Competition.ipynb](JST_Fashion_MNIST_Competition.ipynb) dan jalankan *Run All* (`SEED = 42` untuk hasil deterministik).
