"""
=============================================
TRAIN.PY - Script Utama Training CNN
Jalankan ini untuk melatih model!

Cara pakai:
  python train.py

Setelah selesai:
  - Model disimpan di saved_model/
  - Grafik disimpan di training_history/
=============================================
"""

import os
import sys
import time
import pickle

# Tambahkan folder proyek ke path Python
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# KONFIGURASI TRAINING
# ============================================================
FOLDER_DATASET_TRAIN = 'dataset/train'
FOLDER_DATASET_VAL = 'dataset/val'
FOLDER_MODEL = 'saved_model'
FOLDER_GRAFIK = 'training_history'

JUMLAH_EPOCH = 50        # Berapa kali model belajar seluruh dataset
UKURAN_BATCH = 32        # Berapa gambar diproses sekaligus
LEARNING_RATE = 0.001    # Seberapa besar langkah update weight
UKURAN_GAMBAR = (128, 128)  # Ukuran resize gambar


def main():
    print("=" * 60)
    print("  CNN KLASIFIKASI SAMPAH - PROSES TRAINING")
    print("=" * 60)

    # ---- Import modul ----
    from model.cnn_model import (bangun_model_cnn, simpan_model,
                                  tampilkan_ringkasan_model,
                                  buat_callbacks, NAMA_KELAS)
    from utils.data_loader import (buat_data_generator,
                                    hitung_distribusi_kelas)
    from utils.grafik import (plot_training_history,
                               plot_confusion_matrix,
                               plot_distribusi_dataset)
    from model.matematika import (hitung_akurasi, confusion_matrix,
                                   ringkasan_metrik)
    import numpy as np

    # ============================================================
    # LANGKAH 1: CEK DATASET
    # ============================================================
    print("\n[1/6] Mengecek dataset...")

    if not os.path.exists(FOLDER_DATASET_TRAIN):
        print(f"\n❌ FOLDER DATASET TIDAK DITEMUKAN: {FOLDER_DATASET_TRAIN}")
        print("\nBuat struktur folder berikut dan isi dengan gambar:")
        print("dataset/")
        print("├── train/")
        print("│   ├── kardus/    ← isi gambar kardus")
        print("│   ├── plastik/   ← isi gambar plastik")
        print("│   ├── kaca/      ← isi gambar kaca")
        print("│   ├── kertas/    ← isi gambar kertas")
        print("│   └── logam/     ← isi gambar logam")
        print("└── val/")
        print("    ├── kardus/")
        print("    ├── plastik/")
        print("    ├── kaca/")
        print("    ├── kertas/")
        print("    └── logam/")
        sys.exit(1)

    print("✓ Folder dataset ditemukan!")

    # ============================================================
    # LANGKAH 2: LOAD DATASET DENGAN GENERATOR
    # ============================================================
    print("\n[2/6] Memuat dataset dengan augmentasi...")

    # Generator training dengan augmentasi (flip, rotasi, dll)
    generator_train = buat_data_generator(
        FOLDER_DATASET_TRAIN,
        ukuran=UKURAN_GAMBAR,
        batch_size=UKURAN_BATCH,
        augmentasi=True   # Augmentasi aktif untuk training
    )

    # Generator validasi tanpa augmentasi
    generator_val = buat_data_generator(
        FOLDER_DATASET_VAL,
        ukuran=UKURAN_GAMBAR,
        batch_size=UKURAN_BATCH,
        augmentasi=False  # Tidak perlu augmentasi untuk validasi
    )

    # Hitung statistik dataset
    total_train = generator_train.samples
    total_val = generator_val.samples
    print(f"\n  Gambar training : {total_train}")
    print(f"  Gambar validasi : {total_val}")
    print(f"  Jumlah batch    : {len(generator_train)}")

    # Simpan distribusi kelas
    print("\n  Distribusi kelas training:")
    for kelas, indeks in generator_train.class_indices.items():
        jumlah = sum(1 for l in generator_train.labels if l == indeks)
        print(f"    {kelas:<10}: {jumlah} gambar")

    # ============================================================
    # LANGKAH 3: BANGUN MODEL CNN
    # ============================================================
    print("\n[3/6] Membangun arsitektur CNN...")

    model = bangun_model_cnn(learning_rate=LEARNING_RATE)
    tampilkan_ringkasan_model(model)

    # ============================================================
    # LANGKAH 4: TRAINING MODEL
    # ============================================================
    print(f"\n[4/6] Mulai training ({JUMLAH_EPOCH} epoch)...")
    print(f"  Batch size    : {UKURAN_BATCH}")
    print(f"  Learning rate : {LEARNING_RATE}")
    print("-" * 60)

    # Buat callbacks (checkpoint, early stopping, lr reduce)
    callbacks = buat_callbacks(FOLDER_MODEL)

    # Hitung steps per epoch
    steps_per_epoch = max(1, total_train // UKURAN_BATCH)
    validation_steps = max(1, total_val // UKURAN_BATCH)

    waktu_mulai = time.time()

    # Mulai training
    history = model.fit(
        generator_train,
        steps_per_epoch=steps_per_epoch,
        epochs=JUMLAH_EPOCH,
        validation_data=generator_val,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    waktu_selesai = time.time()
    durasi = waktu_selesai - waktu_mulai
    print(f"\n⏱ Waktu training: {durasi / 60:.1f} menit")

    # ============================================================
    # LANGKAH 5: EVALUASI MODEL
    # ============================================================
    print("\n[5/6] Mengevaluasi model...")

    # Evaluasi pada data validasi
    hasil_eval = model.evaluate(generator_val, verbose=0)
    loss_akhir = hasil_eval[0]
    akurasi_akhir = hasil_eval[1]

    print(f"\n  Loss Validasi    : {loss_akhir:.4f}")
    print(f"  Akurasi Validasi : {akurasi_akhir * 100:.2f}%")

    # Buat confusion matrix manual (sesuai konsep dosen)
    print("\n  Membuat confusion matrix...")
    y_pred_list = []
    y_true_list = []

    generator_val.reset()
    for i in range(len(generator_val)):
        X_batch, y_batch = generator_val[i]
        pred_batch = model.predict(X_batch, verbose=0)
        y_pred_list.extend(np.argmax(pred_batch, axis=1).tolist())
        y_true_list.extend(np.argmax(y_batch, axis=1).tolist())

    # Potong jika lebih dari total validasi
    y_pred_list = y_pred_list[:total_val]
    y_true_list = y_true_list[:total_val]

    # Gunakan fungsi matematika manual dari matematika.py
    hasil_metrik = ringkasan_metrik(
        y_true_list, y_pred_list, NAMA_KELAS
    )
    cm = hasil_metrik['confusion_matrix']

    # ============================================================
    # LANGKAH 6: SIMPAN & VISUALISASI
    # ============================================================
    print("\n[6/6] Menyimpan model dan grafik...")

    # Simpan model dan history
    simpan_model(model, history, FOLDER_MODEL)

    # Simpan confusion matrix
    os.makedirs(FOLDER_GRAFIK, exist_ok=True)
    with open(os.path.join(FOLDER_GRAFIK, 'confusion_matrix.pkl'), 'wb') as f:
        pickle.dump(cm, f)

    # Buat grafik training
    plot_training_history(history.history, FOLDER_GRAFIK)

    # Buat visualisasi confusion matrix
    plot_confusion_matrix(cm, NAMA_KELAS, FOLDER_GRAFIK)

    # ============================================================
    # RINGKASAN AKHIR
    # ============================================================
    print("\n" + "=" * 60)
    print("  TRAINING SELESAI!")
    print("=" * 60)
    print(f"  Akurasi Akhir : {akurasi_akhir * 100:.2f}%")
    print(f"  Loss Akhir    : {loss_akhir:.4f}")
    print(f"  Epoch dijalani: {len(history.history['accuracy'])}")
    print(f"\nFile tersimpan di:")
    print(f"  {FOLDER_MODEL}/model.h5         ← model utama")
    print(f"  {FOLDER_MODEL}/model_terbaik.h5  ← model terbaik")
    print(f"  {FOLDER_MODEL}/history.pkl       ← riwayat training")
    print(f"  {FOLDER_GRAFIK}/                 ← semua grafik")
    print("\nSelanjutnya: jalankan   python app.py   untuk web UI!")
    print("=" * 60)


if __name__ == "__main__":
    main()
