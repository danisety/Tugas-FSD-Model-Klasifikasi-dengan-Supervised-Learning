# Telco Customer Churn Prediction — Supervised Learning (SVM vs. Random Forest)

Proyek Akhir Mata Kuliah **Fundamental Data Science** — Universitas Islam Indonesia.

---

## Anggota Kelompok & Pembagian Tugas

| Peran | Nama Lengkap | NIM | Tanggung Jawab |
| :--- | :--- | :---: | :--- |
| **Ketua Kelompok** | **Muhammad Dimas Satrio Domargo** | `25523262` | **Sel 1–4 & GitHub:** Perumusan masalah, pemuatan dataset, *data preprocessing*, pembagian data (`random_state=25523262`), penyusunan `README.md`, serta pengelolaan repositori GitHub. |
| **Anggota 1** | **Danis Setiyawan** | `25523072` | **Sel 5–6:** *Exploratory Data Analysis* (EDA), pembuatan visualisasi distribusi data, serta penulisan temuan grafik. |
| **Anggota 2** | **Irsyad Faiz Zaki** | `25523128` | **Sel 7–10:** Pembangunan model SVM dan Random Forest, evaluasi metrik & *confusion matrix*, serta penyusunan analisis dan kesimpulan. |

---

## Latar Belakang & Tujuan
* **Rumusan Masalah:** Tingginya tingkat perpindahan pelanggan (*customer churn*) pada industri telekomunikasi berdampak langsung pada penurunan pendapatan, sementara biaya akuisisi pelanggan baru jauh lebih besar dibandingkan biaya mempertahankan pelanggan lama.
* **Tujuan:** Membangun dan membandingkan performa dua model klasifikasi *supervised learning* (**Support Vector Machine** dan **Random Forest**) untuk memprediksi potensi *churn* pelanggan (`Yes` atau `No`).
* **Pengguna Hasil Model:** **Tim Retensi Pelanggan (*Customer Retention*) dan Divisi Pemasaran** untuk memprioritaskan penawaran promo, diskon kontrak jangka panjang, atau peningkatan layanan secara proaktif kepada pelanggan berisiko tinggi.

---

## Dataset & Alur Preprocessing
* **Sumber Dataset:** [Telco Customer Churn (Kaggle / IBM)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
* **Dimensi Data:** `7.043` baris × `21` kolom (data awal) $\rightarrow$ **`7.010` baris × `20` kolom** (data bersih).
* **Tahapan Preprocessing:**
  1. **Penghapusan Kolom ID:** Menghapus `customerID` karena bersifat unik dan tidak relevan untuk prediksi.
  2. **Pembersihan Data:** Mengonversi `TotalCharges` ke format numerik, menghapus **11 baris** *missing values* (0,15%), serta menghapus **22 baris** data duplikat.
  3. **Pembagian Data (`80:20`):** Menggunakan `train_test_split` dengan `stratify=y` dan `random_state=25523262`, menghasilkan **5.608 data latih** dan **1.402 data uji** (1.031 `No` dan 371 `Yes`).
  4. **Transformasi Fitur (`Pipeline`):** Menerapkan `StandardScaler` pada fitur numerik (`tenure`, `MonthlyCharges`, `TotalCharges`) dan `OneHotEncoder(drop="first")` pada fitur kategorikal setelah pembagian data untuk mencegah *data leakage*.

---

## Ringkasan Temuan EDA
* **Imbalanced Target:** Kelas target didominasi pelanggan bertahan (`No`) sebesar **73,51%** dibandingkan pelanggan berhenti (`Yes`) sebesar **26,49%**.
* **Jenis Kontrak:** Pelanggan dengan kontrak bulanan (*Month-to-month*) memiliki tingkat *churn* paling tinggi dibandingkan kontrak 1 tahun maupun 2 tahun.
* **Lama Berlangganan (`tenure`):** Median lama berlangganan pelanggan yang *churn* hanya **~10 bulan**, jauh lebih singkat dibandingkan pelanggan yang bertahan (**~38 bulan**).

---

## Hasil Evaluasi & Perbandingan Model

Evaluasi dilakukan pada **1.402 data uji** dengan fokus deteksi pada kelas positif (`Churn = Yes`):

| Algoritma & Parameter | Accuracy | Precision (`Yes`) | Recall (`Yes`) | F1-Score (`Yes`) | TP / FN / FP / TN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (`kernel='rbf'`, `C=1.0`)** | **0.8117** | **0.6989** | 0.5067 | **0.5875** | 188 / 183 / 81 / 950 |
| **Random Forest (`n_estimators=100`, `max_depth=10`)** | 0.8067 | 0.6773 | **0.5148** | 0.5850 | 191 / 180 / 91 / 940 |

### Kesimpulan Evaluasi
* **Model Terbaik:** **Support Vector Machine (`kernel='rbf'`, `C=1.0`)** dipilih sebagai model terbaik karena unggul pada *Accuracy* (**81,17%**), *Precision* (**69,89%**), dan *F1-Score* (**58,75%**), serta menekan kesalahan prediksi promo (*False Positive* lebih rendah: 81 vs. 91). **Random Forest** dapat menjadi alternatif jika fokus utama adalah memaksimalkan penjaringan pelanggan berisiko (*Recall* **51,48%** vs. **50,67%**).
* **Metrik Prioritas:** **Recall (`Churn = Yes`)**, karena kegagalan mendeteksi pelanggan yang akan berhenti (*False Negative*) berdampak pada hilangnya pelanggan tanpa sempat diberikan program retensi.
* **Saran Pengembangan:** Mengatasi ketidakseimbangan kelas menggunakan `class_weight="balanced"` atau SMOTE serta melakukan *hyperparameter tuning* (`GridSearchCV` / `RandomizedSearchCV`) untuk meningkatkan skor *Recall*.

---

## Cara Menjalankan Notebook
1. Buka file notebook (`.ipynb`) di repositori ini menggunakan **Google Colab**.
2. Klik **Runtime > Run all** untuk mengeksekusi seluruh sel secara berurutan (dataset otomatis dimuat dari repositori terbuka IBM).
