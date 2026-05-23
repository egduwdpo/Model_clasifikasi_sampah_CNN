# ♻️ CNN Klasifikasi Sampah

Proyek **Klasifikasi Gambar Sampah** menggunakan **Convolutional Neural Network (CNN)**  
Mata Kuliah Pemodelan & Simulasi

---

## 📁 Struktur Proyek

```
klasifikasi_sampah/
│
├── app.py                    ← Aplikasi web Flask (jalankan ini!)
├── train.py                  ← Script training CNN
├── demo_matematika.py        ← Demo matematika CNN tanpa numpy
├── buat_dataset_dummy.py     ← Buat gambar dummy untuk uji coba
├── requirements.txt          ← Daftar library
│
├── model/
│   ├── __init__.py
│   ├── matematika.py         ← Semua matematika CNN (TANPA NUMPY)
│   └── cnn_model.py          ← Arsitektur CNN (TensorFlow/Keras)
│
├── utils/
│   ├── __init__.py
│   ├── data_loader.py        ← Memuat & preproses dataset gambar
│   └── grafik.py             ← Membuat grafik & visualisasi
│
├── dataset/
│   ├── train/                ← Gambar untuk training (isi sendiri!)
│   │   ├── kardus/
│   │   ├── plastik/
│   │   ├── kaca/
│   │   ├── kertas/
│   │   └── logam/
│   └── val/                  ← Gambar untuk validasi (isi sendiri!)
│       ├── kardus/
│       ├── plastik/
│       ├── kaca/
│       ├── kertas/
│       └── logam/
│
├── saved_model/              ← Model tersimpan setelah training
│   ├── model.h5
│   ├── model_terbaik.h5
│   ├── history.pkl
│   └── class_names.pkl
│
├── training_history/         ← Grafik training tersimpan
│   ├── grafik_training.png
│   ├── confusion_matrix.png
│   └── confusion_matrix.pkl
│
├── static/
│   ├── css/style.css         ← Tampilan web
│   ├── js/main.js            ← Logika halaman utama
│   ├── js/history.js         ← Grafik halaman history
│   └── uploads/              ← Gambar yang diupload user
│
└── templates/
    ├── index.html            ← Halaman prediksi
    └── history.html          ← Halaman history training
```

---

## 🚀 Cara Instalasi & Menjalankan

### Langkah 1 — Install Python

Pastikan Python 3.9 atau lebih baru sudah terinstall:
```bash
python --version
```

### Langkah 2 — Buat Virtual Environment (Disarankan)

```bash
# Buat virtual environment
python -m venv venv

# Aktifkan (Windows)
venv\Scripts\activate

# Aktifkan (Mac/Linux)
source venv/bin/activate
```

### Langkah 3 — Install Library

```bash
pip install -r requirements.txt
```

Library yang akan terinstall:
- **tensorflow** — untuk membangun & melatih CNN
- **flask** — untuk aplikasi web
- **Pillow** — untuk memproses gambar
- **matplotlib** — untuk grafik
- **numpy** — dipakai Keras internal (bukan untuk matematika manual)

> ⚠️ Instalasi TensorFlow bisa makan waktu 5–10 menit, bersabar ya!

---

## 📸 Langkah 4 — Siapkan Dataset

Dataset tidak disertakan, kamu harus mengumpulkan sendiri.

**Struktur folder yang dibutuhkan:**
```
dataset/
├── train/          ← 80% dari total gambar
│   ├── kardus/     ← foto kardus/karton
│   ├── plastik/    ← foto botol, kantong plastik
│   ├── kaca/       ← foto botol kaca, gelas
│   ├── kertas/     ← foto kertas, koran, majalah
│   └── logam/      ← foto kaleng, besi
└── val/            ← 20% dari total gambar
    ├── kardus/
    ├── plastik/
    ├── kaca/
    ├── kertas/
    └── logam/
```

**Rekomendasi jumlah gambar:**
- Minimal: 100 gambar per kelas (500 total train)
- Bagus  : 500 gambar per kelas (2500 total train)
- Ideal  : 1000+ gambar per kelas

**Sumber dataset:**
- [Kaggle Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
- [TrashNet Dataset](https://github.com/garythung/trashnet)
- Foto sendiri menggunakan kamera HP

**Atau gunakan dataset dummy untuk uji coba dulu:**
```bash
python buat_dataset_dummy.py
```
> ⚠️ Dataset dummy hanya untuk memastikan program berjalan.
> Akurasi tidak akan bagus karena gambarnya cuma warna acak!

---

## 🎓 Langkah 5 — Training Model

Setelah dataset siap:
```bash
python train.py
```

Yang terjadi saat training:
1. Load gambar dari folder `dataset/train/` dan `dataset/val/`
2. Preprocessing: resize ke 128×128, normalisasi pixel
3. Augmentasi gambar (flip, rotasi, zoom)
4. Training CNN 50 epoch
5. Simpan model terbaik ke `saved_model/`
6. Generate grafik ke `training_history/`

Estimasi waktu:
- CPU saja: 30–120 menit (tergantung jumlah data & spesifikasi laptop)
- GPU     : 5–15 menit

---

## 🌐 Langkah 6 — Jalankan Aplikasi Web

```bash
python app.py
```

Lalu buka browser:
```
http://localhost:5000
```

### Fitur Aplikasi Web:

**Halaman Utama (`/`)**
- Upload gambar sampah (drag & drop atau klik)
- Prediksi otomatis oleh CNN
- Tampil kelas prediksi + tingkat kepercayaan
- Grafik probabilitas semua kelas (Chart.js interaktif)

**Halaman History (`/history`)**
- Grafik Akurasi per Epoch
- Grafik Loss per Epoch
- Confusion Matrix interaktif
- Tabel perbandingan konsep dosen vs CNN
- Ringkasan rumus matematika CNN

---

## 🔢 Demo Matematika Manual

Untuk melihat semua operasi matematika CNN tanpa numpy:
```bash
python demo_matematika.py
```

Akan menampilkan step-by-step:
1. Normalisasi pixel
2. Representasi gambar sebagai matriks
3. Konvolusi 2D dengan perhitungan manual
4. ReLU activation
5. Max Pooling
6. Flatten
7. Dense layer (y = Σwx + b)
8. Softmax
9. Cross-entropy loss
10. Gradient descent
11. Akurasi
12. Confusion matrix

---

## 📊 Alur Sistem CNN (Sesuai Dokumen Dosen)

```
Gambar Sampah
      ↓
Preprocessing (resize 128×128, normalisasi /255)
      ↓
Conv2D(32, 3×3) + ReLU        ← blok konvolusi 1
      ↓
MaxPooling2D(2×2)
      ↓
Conv2D(64, 3×3) + ReLU        ← blok konvolusi 2
      ↓
MaxPooling2D(2×2)
      ↓
Conv2D(128, 3×3) + ReLU       ← blok konvolusi 3
      ↓
MaxPooling2D(2×2)
      ↓
Conv2D(256, 3×3) + ReLU       ← blok konvolusi 4
      ↓
MaxPooling2D(2×2)
      ↓
Flatten (2D → 1D)
      ↓
Dense(256) + ReLU + Dropout(0.5)
      ↓
Dense(128) + ReLU + Dropout(0.3)
      ↓
Dense(5) + Softmax             ← 5 kelas output
      ↓
Prediksi Kelas Sampah
```

---

## 📐 Rumus Matematika CNN

| Komponen | Rumus |
|----------|-------|
| Normalisasi | `pixel_normal = pixel / 255` |
| Konvolusi | `Output(i,j) = Σ I(i+m,j+n) × K(m,n) + b` |
| ReLU | `f(x) = max(0, x)` |
| Max Pooling | `Pool(i,j) = max(area 2×2)` |
| Dense Layer | `y = Σ(w × x) + b` |
| Softmax | `P(yᵢ) = e^zᵢ / Σ e^zⱼ` |
| Cross Entropy | `L = -Σ y × log(ŷ)` |
| Gradient Descent | `w_baru = w_lama - α × ∂L/∂w` |
| Akurasi | `Acc = Prediksi Benar / Total Data` |

---

## 🔗 Perbandingan Versi Dosen vs CNN

| Komponen | Versi Dosen | Versi CNN |
|----------|-------------|-----------|
| Data | Penjualan | Gambar Sampah |
| Prediksi | Angka (regresi) | Kelas (klasifikasi) |
| Error | RMSE | Loss (Cross Entropy) |
| Evaluasi | Korelasi | Confusion Matrix |
| Grafik | Plot regresi | Accuracy & Loss Graph |
| Model Terbaik | RMSE terkecil | Akurasi tertinggi |

---

## ❓ Troubleshooting

**`ModuleNotFoundError: No module named 'tensorflow'`**
```bash
pip install tensorflow
```

**`FileNotFoundError: Model tidak ditemukan`**
```bash
# Jalankan training dulu
python train.py
```

**`Port 5000 sudah dipakai`**
```bash
# Edit app.py baris terakhir, ganti port
app.run(port=5001)
```

**Training terlalu lama (CPU)**
- Kurangi `JUMLAH_EPOCH` di `train.py` (misalnya ke 10)
- Kurangi `UKURAN_BATCH` menjadi 16
- Kurangi ukuran gambar dari 128 ke 64 di `cnn_model.py`

---

*CNN Klasifikasi Sampah — Mata Kuliah Pemodelan & Simulasi*
