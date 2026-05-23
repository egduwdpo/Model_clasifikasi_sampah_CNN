"""
=============================================
ARSITEKTUR MODEL CNN - Menggunakan TensorFlow/Keras
Sesuai alur sistem dari dokumen dosen:
Gambar → Preprocessing → Conv → ReLU → Pooling
       → Flatten → Dense → Softmax → Prediksi
=============================================
"""

import os
import pickle

# TensorFlow digunakan untuk training (komputasi GPU)
# Matematika manual ada di matematika.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models


# ============================================================
# DAFTAR KELAS SAMPAH
# ============================================================
NAMA_KELAS = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']
JUMLAH_KELAS = len(NAMA_KELAS)

# Ukuran gambar input (sesuai dokumen: 128x128x3)
UKURAN_GAMBAR = (128, 128)
BENTUK_INPUT = (128, 128, 3)  # tinggi × lebar × RGB


# ============================================================
# MEMBANGUN ARSITEKTUR CNN
# ============================================================

def bangun_model_cnn(learning_rate=0.001):
    """
    Membangun model CNN untuk klasifikasi sampah.

    Arsitektur:
    Input (128×128×3)
        ↓
    Conv2D(32, 3×3) + ReLU      ← mendeteksi fitur dasar
        ↓
    MaxPooling2D(2×2)            ← mengecilkan feature map
        ↓
    Conv2D(64, 3×3) + ReLU      ← mendeteksi fitur kompleks
        ↓
    MaxPooling2D(2×2)
        ↓
    Conv2D(128, 3×3) + ReLU     ← mendeteksi fitur abstrak
        ↓
    MaxPooling2D(2×2)
        ↓
    Flatten                      ← 2D → 1D vektor
        ↓
    Dense(256) + ReLU            ← neuron pengambil keputusan
        ↓
    Dropout(0.5)                 ← mencegah overfitting
        ↓
    Dense(128) + ReLU
        ↓
    Dense(5) + Softmax           ← 5 kelas sampah
        ↓
    Prediksi Kelas

    Parameter:
    - learning_rate : kecepatan belajar Adam optimizer

    Return:
    - model Keras yang sudah dikompilasi
    """

    # --- Mulai bangun model sequential ---
    model = models.Sequential(name="CNN_Klasifikasi_Sampah")

    # ---- BLOK KONVOLUSI 1 ----
    # 32 filter ukuran 3×3, padding 'same' agar ukuran tidak berkurang
    model.add(layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        padding='same',
        activation='relu',
        input_shape=BENTUK_INPUT,
        name='conv1'
    ))
    # Batch Normalization mempercepat training
    model.add(layers.BatchNormalization(name='bn1'))
    # Max Pooling 2×2 mengecilkan feature map setengahnya
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name='pool1'))

    # ---- BLOK KONVOLUSI 2 ----
    # 64 filter untuk menangkap fitur lebih kompleks
    model.add(layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        padding='same',
        activation='relu',
        name='conv2'
    ))
    model.add(layers.BatchNormalization(name='bn2'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name='pool2'))

    # ---- BLOK KONVOLUSI 3 ----
    # 128 filter untuk fitur tingkat tinggi
    model.add(layers.Conv2D(
        filters=128,
        kernel_size=(3, 3),
        padding='same',
        activation='relu',
        name='conv3'
    ))
    model.add(layers.BatchNormalization(name='bn3'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name='pool3'))

    # ---- BLOK KONVOLUSI 4 ----
    model.add(layers.Conv2D(
        filters=256,
        kernel_size=(3, 3),
        padding='same',
        activation='relu',
        name='conv4'
    ))
    model.add(layers.BatchNormalization(name='bn4'))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name='pool4'))

    # ---- FLATTEN ----
    # Mengubah matriks 2D → vektor 1D
    # Sesuai dokumen: [1,2;3,4] → [1,2,3,4]
    model.add(layers.Flatten(name='flatten'))

    # ---- DENSE LAYER ----
    # Sesuai dokumen: y = Σ(w×x) + b
    model.add(layers.Dense(256, activation='relu', name='dense1'))
    # Dropout: matikan 50% neuron acak saat training (cegah overfitting)
    model.add(layers.Dropout(0.5, name='dropout1'))

    model.add(layers.Dense(128, activation='relu', name='dense2'))
    model.add(layers.Dropout(0.3, name='dropout2'))

    # ---- OUTPUT LAYER ----
    # 5 neuron = 5 kelas sampah
    # Softmax menghasilkan probabilitas (Rumus: e^z_i / Σ e^z_j)
    model.add(layers.Dense(JUMLAH_KELAS, activation='softmax', name='output'))

    # ---- COMPILE MODEL ----
    # Loss: Categorical Crossentropy (L = -Σ y×log(ŷ))
    # Optimizer: Adam (gradient descent yang adaptif)
    # Metric: Accuracy (Prediksi Benar / Total Data)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def tampilkan_ringkasan_model(model):
    """
    Mencetak ringkasan arsitektur model CNN.
    """
    print("\n" + "=" * 60)
    print("ARSITEKTUR MODEL CNN KLASIFIKASI SAMPAH")
    print("=" * 60)
    model.summary()
    print("\nKelas yang dikenali:", NAMA_KELAS)
    print(f"Ukuran Input: {BENTUK_INPUT}")
    print(f"Jumlah Kelas: {JUMLAH_KELAS}")
    total_params = model.count_params()
    print(f"Total Parameter: {total_params:,}")
    print("=" * 60)


# ============================================================
# SIMPAN & MUAT MODEL
# ============================================================

def simpan_model(model, history, folder='saved_model'):
    """
    Menyimpan model yang sudah ditraining ke disk.

    File yang disimpan:
    - saved_model/model.h5          → arsitektur + weight
    - saved_model/history.pkl       → riwayat training
    - saved_model/class_names.pkl   → nama kelas
    """
    os.makedirs(folder, exist_ok=True)

    # Simpan model H5 (format Keras)
    model_path = os.path.join(folder, 'model.h5')
    model.save(model_path)
    print(f"✓ Model disimpan: {model_path}")

    # Simpan history training
    history_path = os.path.join(folder, 'history.pkl')
    with open(history_path, 'wb') as f:
        pickle.dump(history.history, f)
    print(f"✓ History disimpan: {history_path}")

    # Simpan nama kelas
    class_path = os.path.join(folder, 'class_names.pkl')
    with open(class_path, 'wb') as f:
        pickle.dump(NAMA_KELAS, f)
    print(f"✓ Nama kelas disimpan: {class_path}")


def muat_model(folder='saved_model'):
    """
    Memuat model yang sudah ditraining dari disk.

    Return:
    - model   : model Keras yang sudah ditraining
    - history : riwayat training (loss, accuracy per epoch)
    - kelas   : nama kelas
    """
    model_path = os.path.join(folder, 'model.h5')
    history_path = os.path.join(folder, 'history.pkl')
    class_path = os.path.join(folder, 'class_names.pkl')

    # Cek apakah file ada
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model tidak ditemukan di {model_path}. "
            "Jalankan train.py terlebih dahulu!"
        )

    # Muat model
    model = keras.models.load_model(model_path)
    print(f"✓ Model dimuat dari: {model_path}")

    # Muat history
    history = {}
    if os.path.exists(history_path):
        with open(history_path, 'rb') as f:
            history = pickle.load(f)

    # Muat nama kelas
    kelas = NAMA_KELAS
    if os.path.exists(class_path):
        with open(class_path, 'rb') as f:
            kelas = pickle.load(f)

    return model, history, kelas


def cek_model_ada(folder='saved_model'):
    """
    Mengecek apakah model sudah ada (sudah ditraining).
    Return True jika ada, False jika belum.
    """
    return os.path.exists(os.path.join(folder, 'model.h5'))


# ============================================================
# CALLBACK UNTUK TRAINING
# ============================================================

def buat_callbacks(folder='saved_model'):
    """
    Membuat callbacks untuk mengontrol proses training.

    Callbacks yang digunakan:
    1. ModelCheckpoint  : simpan model terbaik otomatis
    2. EarlyStopping    : berhenti jika tidak ada kemajuan
    3. ReduceLROnPlateau: kurangi learning rate jika stagnan
    """
    os.makedirs(folder, exist_ok=True)

    callbacks = [
        # Simpan model terbaik berdasarkan val_accuracy
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(folder, 'model_terbaik.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        # Berhenti training jika val_loss tidak turun selama 10 epoch
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # Kurangi learning rate jika val_loss stagnan selama 5 epoch
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]

    return callbacks


# ============================================================
# PREDIKSI GAMBAR BARU
# ============================================================

def prediksi_gambar(model, gambar_array, nama_kelas=None):
    """
    Melakukan prediksi pada satu gambar.

    Parameter:
    - model       : model CNN yang sudah ditraining
    - gambar_array: array gambar (128×128×3) sudah dinormalisasi

    Return:
    - dict berisi:
      - 'kelas'        : nama kelas prediksi
      - 'indeks'       : indeks kelas prediksi
      - 'probabilitas' : dict {kelas: probabilitas}
      - 'kepercayaan'  : nilai kepercayaan tertinggi (%)
    """
    if nama_kelas is None:
        nama_kelas = NAMA_KELAS

    import numpy as np

    # Tambahkan dimensi batch: (128,128,3) → (1,128,128,3)
    if len(gambar_array.shape) == 3:
        gambar_batch = np.expand_dims(gambar_array, axis=0)
    else:
        gambar_batch = gambar_array

    # Lakukan prediksi (forward propagation)
    output_softmax = model.predict(gambar_batch, verbose=0)[0]

    # Ambil kelas dengan probabilitas tertinggi
    indeks_prediksi = int(np.argmax(output_softmax))
    kelas_prediksi = nama_kelas[indeks_prediksi]
    kepercayaan = float(output_softmax[indeks_prediksi]) * 100

    # Buat dict probabilitas untuk semua kelas
    prob_dict = {
        nama: float(prob) * 100
        for nama, prob in zip(nama_kelas, output_softmax)
    }

    return {
        'kelas': kelas_prediksi,
        'indeks': indeks_prediksi,
        'probabilitas': prob_dict,
        'kepercayaan': kepercayaan
    }
