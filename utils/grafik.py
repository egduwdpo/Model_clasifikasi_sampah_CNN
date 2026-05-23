"""
=============================================
GRAFIK & VISUALISASI - Sesuai Konsep Dosen
Grafik accuracy, loss, dan confusion matrix
=============================================
"""

import os
import matplotlib
matplotlib.use('Agg')  # Mode non-interaktif (untuk server/web)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ============================================================
# WARNA TEMA
# ============================================================
WARNA_AKURASI = '#2196F3'       # Biru
WARNA_VAL_AKURASI = '#4CAF50'   # Hijau
WARNA_LOSS = '#F44336'          # Merah
WARNA_VAL_LOSS = '#FF9800'      # Oranye
NAMA_KELAS = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']


# ============================================================
# GRAFIK ACCURACY & LOSS PER EPOCH
# ============================================================

def plot_training_history(history, folder_simpan='training_history'):
    """
    Membuat grafik Accuracy dan Loss per Epoch.

    Sesuai konsep dosen:
    - Accuracy Graph: menunjukkan model makin pintar atau tidak
    - Loss Graph    : menunjukkan error makin kecil atau tidak

    Parameter:
    - history      : dict riwayat training dari Keras
    - folder_simpan: folder untuk menyimpan gambar grafik

    Return:
    - path file grafik yang disimpan
    """
    os.makedirs(folder_simpan, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Grafik Training CNN - Klasifikasi Sampah',
                 fontsize=14, fontweight='bold', y=1.02)

    epochs = range(1, len(history.get('accuracy', [])) + 1)

    # ---- Grafik Akurasi ----
    ax1.plot(epochs, history.get('accuracy', []),
             color=WARNA_AKURASI, linewidth=2, marker='o',
             markersize=4, label='Training Accuracy')

    if 'val_accuracy' in history:
        ax1.plot(epochs, history['val_accuracy'],
                 color=WARNA_VAL_AKURASI, linewidth=2,
                 linestyle='--', marker='s', markersize=4,
                 label='Validation Accuracy')

    ax1.set_title('Grafik Akurasi per Epoch', fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Akurasi')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])

    # Tambahkan nilai akurasi akhir
    if history.get('accuracy'):
        akurasi_akhir = history['accuracy'][-1]
        ax1.annotate(
            f'Train: {akurasi_akhir:.2%}',
            xy=(len(epochs), akurasi_akhir),
            xytext=(-50, 10), textcoords='offset points',
            fontsize=9, color=WARNA_AKURASI
        )

    # ---- Grafik Loss ----
    ax2.plot(epochs, history.get('loss', []),
             color=WARNA_LOSS, linewidth=2, marker='o',
             markersize=4, label='Training Loss')

    if 'val_loss' in history:
        ax2.plot(epochs, history['val_loss'],
                 color=WARNA_VAL_LOSS, linewidth=2,
                 linestyle='--', marker='s', markersize=4,
                 label='Validation Loss')

    ax2.set_title('Grafik Loss per Epoch', fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    # Simpan grafik
    path_file = os.path.join(folder_simpan, 'grafik_training.png')
    plt.savefig(path_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Grafik training disimpan: {path_file}")
    return path_file


# ============================================================
# CONFUSION MATRIX VISUAL
# ============================================================

def plot_confusion_matrix(matrix, nama_kelas=None,
                          folder_simpan='training_history'):
    """
    Membuat visualisasi Confusion Matrix.

    Sesuai konsep dosen - menunjukkan:
    - Model sering salah prediksi kelas mana
    - Diagonal utama = prediksi benar
    - Di luar diagonal = salah klasifikasi

    Parameter:
    - matrix       : confusion matrix [n×n]
    - nama_kelas   : list nama kelas
    - folder_simpan: folder penyimpanan

    Return:
    - path file grafik
    """
    if nama_kelas is None:
        nama_kelas = NAMA_KELAS

    os.makedirs(folder_simpan, exist_ok=True)
    n = len(nama_kelas)

    fig, ax = plt.subplots(figsize=(8, 7))

    # Normalisasi untuk warna
    matrix_total = [sum(baris) for baris in matrix]

    # Gambar heatmap manual
    max_val = max(matrix[i][j] for i in range(n) for j in range(n))

    for i in range(n):
        for j in range(n):
            nilai = matrix[i][j]
            # Warna berdasarkan nilai
            if i == j:
                # Diagonal = hijau (prediksi benar)
                intensitas = nilai / max(max_val, 1)
                warna = (0.2, 0.6 + 0.4 * intensitas, 0.2)
            else:
                # Off-diagonal = merah (prediksi salah)
                intensitas = nilai / max(max_val, 1)
                warna = (0.6 + 0.4 * intensitas, 0.2, 0.2) if nilai > 0 else (0.95, 0.95, 0.95)

            rect = plt.Rectangle([j - 0.5, i - 0.5], 1, 1,
                                  color=warna, alpha=0.8)
            ax.add_patch(rect)

            # Tulis nilai di tengah kotak
            warna_teks = 'white' if nilai > max_val * 0.5 else 'black'
            ax.text(j, i, str(nilai),
                    ha='center', va='center',
                    fontsize=11, fontweight='bold',
                    color=warna_teks)

    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(nama_kelas, rotation=45, ha='right')
    ax.set_yticklabels(nama_kelas)
    ax.set_xlabel('Prediksi Model', fontweight='bold')
    ax.set_ylabel('Label Sebenarnya', fontweight='bold')
    ax.set_title('Confusion Matrix - Klasifikasi Sampah',
                 fontsize=13, fontweight='bold', pad=20)

    # Invert y axis
    ax.invert_yaxis()

    # Legend
    benar_patch = mpatches.Patch(color='#2E9B2E', label='Prediksi Benar (diagonal)')
    salah_patch = mpatches.Patch(color='#9B2E2E', label='Prediksi Salah')
    ax.legend(handles=[benar_patch, salah_patch],
              loc='upper right', bbox_to_anchor=(1.0, -0.15),
              ncol=2)

    plt.tight_layout()

    path_file = os.path.join(folder_simpan, 'confusion_matrix.png')
    plt.savefig(path_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Confusion matrix disimpan: {path_file}")
    return path_file


# ============================================================
# GRAFIK DISTRIBUSI DATASET
# ============================================================

def plot_distribusi_dataset(distribusi, folder_simpan='training_history'):
    """
    Membuat grafik bar distribusi jumlah gambar per kelas.

    Membantu melihat apakah dataset seimbang atau tidak.
    """
    os.makedirs(folder_simpan, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    kelas = list(distribusi.keys())
    jumlah = list(distribusi.values())
    warna = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

    bars = ax.bar(kelas, jumlah, color=warna, alpha=0.8, edgecolor='white')

    # Tambahkan label nilai di atas bar
    for bar, nilai in zip(bars, jumlah):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(nilai), ha='center', va='bottom', fontweight='bold')

    ax.set_title('Distribusi Dataset per Kelas Sampah',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Kelas Sampah')
    ax.set_ylabel('Jumlah Gambar')
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()

    path_file = os.path.join(folder_simpan, 'distribusi_dataset.png')
    plt.savefig(path_file, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✓ Grafik distribusi disimpan: {path_file}")
    return path_file


# ============================================================
# GRAFIK PROBABILITAS PREDIKSI (untuk Web UI)
# ============================================================

def plot_probabilitas_prediksi(prob_dict, kelas_prediksi,
                               folder_simpan='static/uploads'):
    """
    Membuat grafik bar probabilitas untuk setiap kelas.
    Digunakan di Web UI untuk menampilkan hasil prediksi.

    Parameter:
    - prob_dict     : dict {nama_kelas: probabilitas%}
    - kelas_prediksi: kelas yang diprediksi (untuk highlight)
    - folder_simpan : folder penyimpanan

    Return:
    - path file grafik
    """
    os.makedirs(folder_simpan, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))

    kelas = list(prob_dict.keys())
    probs = list(prob_dict.values())

    # Warna: biru untuk prediksi, abu untuk lainnya
    warna = ['#2196F3' if k == kelas_prediksi else '#B0BEC5'
             for k in kelas]

    bars = ax.barh(kelas, probs, color=warna, alpha=0.85,
                   edgecolor='white', height=0.6)

    # Label persentase di ujung bar
    for bar, prob in zip(bars, probs):
        ax.text(min(prob + 1, 97), bar.get_y() + bar.get_height() / 2,
                f'{prob:.1f}%',
                va='center', ha='left', fontsize=10, fontweight='bold')

    ax.set_xlim(0, 105)
    ax.set_xlabel('Probabilitas (%)')
    ax.set_title('Hasil Klasifikasi - Distribusi Probabilitas',
                 fontweight='bold', fontsize=11)
    ax.grid(True, axis='x', alpha=0.3)
    ax.invert_yaxis()  # Kelas pertama di atas

    plt.tight_layout()

    import time
    nama_file = f'hasil_prediksi_{int(time.time())}.png'
    path_file = os.path.join(folder_simpan, nama_file)
    plt.savefig(path_file, dpi=120, bbox_inches='tight')
    plt.close()

    return path_file, nama_file
