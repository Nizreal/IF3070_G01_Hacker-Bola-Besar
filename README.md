# Tugas Besar 2 IF3070 - Dasar Inteligensi Artifisial

**Kelompok 01 - Hacker Bola Besar**

Repository ini berisi implementasi algoritma *supervised learning* **from scratch** (NumPy/Python) untuk Tugas Besar 2 IF3070 pada dua dataset Kaggle:

1. **Klasifikasi Deteksi Situs Phishing** (`src/notebooks/notebook_klasifikasi.ipynb`): membandingkan **KNN**, **Decision Tree Learning (CART)**, **Logistic Regression** (None, L1, L2, Elastic Net), dan **Categorical Naive Bayes** (Standard & CFW) terhadap `scikit-learn`.
2. **Regresi Prediksi Rating Pemain Sepak Bola** (`src/notebooks/notebook_regression.ipynb`): mengimplementasikan **Linear Regression** *from scratch* beserta pipeline *preprocessing* dan evaluasinya.

---

## Struktur Repository

```text
IF3070_G01_Hacker-Bola-Besar/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── bola/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── sample_submission.csv
│   └── phishing/
│       ├── train.csv
│       ├── test.csv
│       └── sample_submission.csv
├── docs/
│   └── .gitkeep
├── output/
│   ├── .gitkeep
│   ├── dtl_tree.png
│   ├── lr_logloss_trajectory.mp4
│   └── regression_submission.csv
│   ├── klasifikasi_submission.csv
└── src/
    ├── models/
    │   ├── dtl.py
    │   ├── knn.py
    │   ├── linear_regression.py
    │   ├── logistic_regression.py
    │   └── naive_bayes.py
    ├── notebooks/
    │   ├── notebook_klasifikasi.ipynb
    │   └── notebook_regression.ipynb
    └── preprocessing/
        ├── clean.py
        ├── dataset.py
        └── preprocessing_regresi_linear.py
```

---

## Setup dan Cara Menjalankan

### 1. Prasyarat & Instalasi
Pastikan Python 3.10+ sudah terpasang, lalu install *dependencies* dari root repository:

```bash
pip install -r requirements.txt
```

*(Opsional)* Untuk merender video animasi kontur *log-loss* (`output/lr_logloss_trajectory.mp4`) jika `ffmpeg` belum tersedia di sistem:

```bash
pip install imageio-ffmpeg
```

### 2. Menjalankan Program
Buka dan jalankan seluruh sel secara berurutan dari root repository melalui Jupyter / VS Code, atau lewat terminal dengan `nbconvert`:

```bash
# Notebook Klasifikasi Phishing -> output/klasifikasi_submission.csv, output/dtl_tree.png, output/lr_logloss_trajectory.mp4
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 src/notebooks/notebook_klasifikasi.ipynb

# Notebook Regresi Sepak Bola -> output/regression_submission.csv
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 src/notebooks/notebook_regression.ipynb
```

---

## Pembagian Tugas Anggota Kelompok

| NIM | Nama | Pembagian Tugas |
| :--- | :--- | :--- |
| **18224007** | Faizal Ali | Implementasi `logistic_regression.py` (None, L1, L2, Elastic Net, L-BFGS, animasi kontur *log-loss*) & integrasi `notebook_klasifikasi.ipynb` |
| **18224049** | Nizham Rafa Lazuardi | Implementasi `dtl.py` (CART, penanganan `NaN` native, visualisasi top-N tree) & integrasi `notebook_klasifikasi.ipynb` |
| **18224052** | Arkandhiya Ibrahim Dewantara | Implementasi `naive_bayes.py` (Categorical Naive Bayes Standard & CFW) |
| **18224055** | Adrian Akhdan Assyauqi | Implementasi `linear_regression.py`, *preprocessing* regresi (`preprocessing_regresi_linear.py`), & `notebook_regression.ipynb` |
| **18224089** | Muhammad Azikra Wira Pratama | Implementasi `knn.py` & integrasi `notebook_klasifikasi.ipynb` |
