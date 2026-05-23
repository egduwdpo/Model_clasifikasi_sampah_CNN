"""
=============================================
DATA LOADER - Memuat dan Memproses Dataset Gambar
Alur: Load Gambar → Resize → Normalisasi → Split Train/Val
=============================================
"""

import os
from PIL import Image
import random


# ============================================================
# KONFIGURASI
# ============================================================
NAMA_KELAS = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']
UKURAN_TARGET = (128, 128)  # Resize semua gambar ke ukuran ini
EKSTENSI_VALID = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ============================================================
# LOAD DATASET DARI FOLDER
# ============================================================

def muat_dataset(folder_dataset, ukuran=UKURAN_TARGET):
    """
    Memuat semua gambar dari struktur folder dataset.

    Struktur folder yang diharapkan:
    dataset/
    ├── train/
    │   ├── kardus/    ← folder per kelas
    │   ├── plastik/
    │   ├── kaca/
    │   ├── kertas/
    │   └── logam/
    └── val/
        ├── kardus/
        ├── plastik/
        ├── kaca/
        ├── kertas/
        └── logam/

    Parameter:
    - folder_dataset : path ke folder train atau val
    - ukuran         : tuple (tinggi, lebar) untuk resize

    Return:
    - gambar_list : list array gambar [N × H × W × 3]
    - label_list  : list indeks kelas [N]
    - nama_kelas  : list nama kelas yang ditemukan
    """
    import numpy as np

    gambar_list = []
    label_list = []
    nama_kelas_ditemukan = []

    # Cek folder ada
    if not os.path.exists(folder_dataset):
        raise FileNotFoundError(
            f"Folder dataset tidak ditemukan: {folder_dataset}\n"
            "Buat folder dan isi dengan gambar terlebih dahulu."
        )

    # Urutkan kelas agar konsisten dengan NAMA_KELAS
    subfolder = sorted(os.listdir(folder_dataset))

    print(f"\nMemuat dataset dari: {folder_dataset}")
    print(f"Kelas yang ditemukan: {subfolder}")

    for indeks_kelas, nama_kelas in enumerate(subfolder):
        path_kelas = os.path.join(folder_dataset, nama_kelas)

        # Lewati jika bukan folder
        if not os.path.isdir(path_kelas):
            continue

        nama_kelas_ditemukan.append(nama_kelas)
        jumlah_gambar = 0

        # Baca semua file gambar dalam folder
        for nama_file in os.listdir(path_kelas):
            ekstensi = os.path.splitext(nama_file)[1].lower()
            if ekstensi not in EKSTENSI_VALID:
                continue

            path_gambar = os.path.join(path_kelas, nama_file)

            try:
                # Muat gambar dengan PIL
                gambar = Image.open(path_gambar)

                # Konversi ke RGB (jika grayscale atau RGBA)
                gambar = gambar.convert('RGB')

                # Resize ke ukuran target (128×128)
                gambar = gambar.resize(ukuran)

                # Konversi ke array numpy
                arr = np.array(gambar, dtype=np.float32)

                # Normalisasi pixel: [0, 255] → [0.0, 1.0]
                # Rumus: pixel_normal = pixel / 255.0
                arr = arr / 255.0

                gambar_list.append(arr)
                label_list.append(indeks_kelas)
                jumlah_gambar += 1

            except Exception as e:
                print(f"  ⚠ Gagal baca {nama_file}: {e}")

        print(f"  {nama_kelas:<10}: {jumlah_gambar} gambar")

    if len(gambar_list) == 0:
        raise ValueError(
            "Tidak ada gambar yang berhasil dimuat! "
            "Pastikan dataset sudah diisi dengan gambar."
        )

    # Konversi ke array numpy
    X = np.array(gambar_list)   # Shape: (N, 128, 128, 3)
    y = np.array(label_list)    # Shape: (N,)

    print(f"\nTotal gambar dimuat: {len(X)}")
    print(f"Bentuk data X: {X.shape}")

    return X, y, nama_kelas_ditemukan


def one_hot_encode(label_array, n_kelas):
    """
    Mengubah label indeks menjadi one-hot vector.

    Contoh (5 kelas):
    Indeks 0 (kardus)  → [1, 0, 0, 0, 0]
    Indeks 1 (plastik) → [0, 1, 0, 0, 0]
    Indeks 2 (kaca)    → [0, 0, 1, 0, 0]

    Parameter:
    - label_array : array indeks kelas
    - n_kelas     : jumlah total kelas

    Return:
    - matrix one-hot
    """
    import numpy as np
    return np.eye(n_kelas, dtype=np.float32)[label_array]


def buat_data_generator(folder_dataset, ukuran=UKURAN_TARGET,
                        batch_size=32, augmentasi=True):
    """
    Membuat data generator dengan augmentasi untuk training.

    Augmentasi membantu model lebih general dengan:
    - Flip horizontal (cermin kiri-kanan)
    - Rotasi acak
    - Pergeseran zoom
    - Perubahan brightness

    Parameter:
    - folder_dataset : path folder dataset
    - ukuran         : ukuran gambar target
    - batch_size     : jumlah gambar per batch
    - augmentasi     : True untuk training, False untuk validasi

    Return:
    - generator Keras ImageDataGenerator
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if augmentasi:
        # Generator dengan augmentasi untuk training
        generator = ImageDataGenerator(
            rescale=1. / 255,           # Normalisasi pixel
            rotation_range=20,          # Rotasi ±20 derajat
            width_shift_range=0.2,      # Geser horizontal ±20%
            height_shift_range=0.2,     # Geser vertikal ±20%
            horizontal_flip=True,       # Flip horizontal
            zoom_range=0.2,             # Zoom ±20%
            brightness_range=[0.8, 1.2],  # Brightness ±20%
            fill_mode='nearest'         # Isi piksel kosong
        )
    else:
        # Generator tanpa augmentasi untuk validasi/test
        generator = ImageDataGenerator(rescale=1. / 255)

    # Load gambar dari folder
    data_flow = generator.flow_from_directory(
        folder_dataset,
        target_size=ukuran,
        batch_size=batch_size,
        class_mode='categorical',   # One-hot encoding otomatis
        classes=NAMA_KELAS,         # Urutan kelas yang konsisten
        shuffle=True if augmentasi else False
    )

    return data_flow


def hitung_distribusi_kelas(label_array, nama_kelas):
    """
    Menghitung distribusi jumlah gambar per kelas.
    Berguna untuk melihat apakah dataset seimbang.

    Parameter:
    - label_array : array indeks kelas
    - nama_kelas  : list nama kelas

    Return:
    - dict {nama_kelas: jumlah}
    """
    distribusi = {nama: 0 for nama in nama_kelas}

    for indeks in label_array:
        if indeks < len(nama_kelas):
            distribusi[nama_kelas[indeks]] += 1

    print("\nDistribusi Dataset:")
    total = len(label_array)
    for nama, jumlah in distribusi.items():
        persentase = (jumlah / total * 100) if total > 0 else 0
        bar = "█" * int(persentase / 2)
        print(f"  {nama:<10}: {jumlah:4d} ({persentase:.1f}%) {bar}")

    return distribusi


def preproses_gambar_tunggal(path_gambar, ukuran=UKURAN_TARGET):
    """
    Memproses satu gambar untuk prediksi.

    Alur: Baca → RGB → Resize → Normalisasi → Tambah dimensi batch

    Parameter:
    - path_gambar : path ke file gambar
    - ukuran      : ukuran target resize

    Return:
    - array numpy shape (1, H, W, 3) siap prediksi
    """
    import numpy as np

    # Buka gambar
    gambar = Image.open(path_gambar)

    # Pastikan RGB
    gambar = gambar.convert('RGB')

    # Resize
    gambar = gambar.resize(ukuran)

    # Konversi ke array
    arr = np.array(gambar, dtype=np.float32)

    # Normalisasi
    arr = arr / 255.0

    # Tambah dimensi batch: (H, W, 3) → (1, H, W, 3)
    arr = np.expand_dims(arr, axis=0)

    return arr
