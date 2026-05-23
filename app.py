"""
=============================================
APP.PY - Aplikasi Web Flask
Tampilan UI untuk mengupload gambar & lihat hasil prediksi

Cara jalankan:
  python app.py
Lalu buka: http://localhost:5000
=============================================
"""

import os
import sys
import uuid
import pickle
import time

from flask import (Flask, render_template, request,
                   jsonify, send_from_directory, url_for)
from PIL import Image
from werkzeug.utils import secure_filename

# Tambahkan folder proyek ke path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# KONFIGURASI FLASK
# ============================================================
app = Flask(__name__)

# Folder penyimpanan gambar upload
UPLOAD_FOLDER = os.path.join('static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'webp'}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
app.secret_key = 'cnn-sampah-secret-key-2024'

# Buat folder upload jika belum ada
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================================
# VARIABEL GLOBAL - Model & History
# ============================================================
MODEL_CNN = None          # Model yang sudah ditraining
HISTORY_TRAINING = {}     # Riwayat training
NAMA_KELAS = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']
MODEL_TERSEDIA = False


def muat_model_global():
    """
    Memuat model CNN dari disk ke memory.
    Dipanggil saat aplikasi pertama kali dijalankan.
    """
    global MODEL_CNN, HISTORY_TRAINING, MODEL_TERSEDIA

    try:
        from model.cnn_model import muat_model
        MODEL_CNN, HISTORY_TRAINING, _ = muat_model('saved_model')
        MODEL_TERSEDIA = True
        print("✓ Model berhasil dimuat!")
    except FileNotFoundError:
        MODEL_TERSEDIA = False
        print("⚠ Model belum ada. Jalankan train.py terlebih dahulu.")
    except Exception as e:
        MODEL_TERSEDIA = False
        print(f"⚠ Gagal muat model: {e}")


def cek_ekstensi(nama_file):
    """Memeriksa apakah ekstensi file diizinkan."""
    return ('.' in nama_file and
            nama_file.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS)


# ============================================================
# ROUTE: HALAMAN UTAMA
# ============================================================

@app.route('/')
def halaman_utama():
    """
    Menampilkan halaman utama dengan form upload gambar.
    """
    return render_template(
        'index.html',
        model_tersedia=MODEL_TERSEDIA,
        nama_kelas=NAMA_KELAS
    )


# ============================================================
# ROUTE: PREDIKSI GAMBAR
# ============================================================

@app.route('/prediksi', methods=['POST'])
def prediksi():
    """
    Menerima gambar upload dan mengembalikan hasil prediksi.

    Alur:
    1. Terima file gambar dari form
    2. Simpan ke folder uploads
    3. Preproses gambar (resize, normalisasi)
    4. Forward propagation melalui CNN
    5. Softmax → probabilitas per kelas
    6. Kembalikan hasil sebagai JSON
    """
    # Cek model tersedia
    if not MODEL_TERSEDIA or MODEL_CNN is None:
        return jsonify({
            'sukses': False,
            'pesan': 'Model belum tersedia. Jalankan train.py terlebih dahulu!'
        }), 400

    # Cek ada file yang diupload
    if 'gambar' not in request.files:
        return jsonify({
            'sukses': False,
            'pesan': 'Tidak ada file gambar yang dipilih.'
        }), 400

    file = request.files['gambar']

    # Cek nama file tidak kosong
    if file.filename == '':
        return jsonify({
            'sukses': False,
            'pesan': 'Nama file kosong.'
        }), 400

    # Cek ekstensi valid
    if not cek_ekstensi(file.filename):
        return jsonify({
            'sukses': False,
            'pesan': f'Format file tidak didukung. Gunakan: {", ".join(ALLOWED_EXTENSIONS)}'
        }), 400

    try:
        # Simpan file dengan nama unik
        ekstensi = file.filename.rsplit('.', 1)[1].lower()
        nama_unik = f"{uuid.uuid4().hex}.{ekstensi}"
        path_simpan = os.path.join(UPLOAD_FOLDER, nama_unik)
        file.save(path_simpan)

        # ---- Preproses Gambar ----
        from utils.data_loader import preproses_gambar_tunggal
        gambar_array = preproses_gambar_tunggal(path_simpan)

        # ---- Prediksi dengan CNN ----
        from model.cnn_model import prediksi_gambar
        hasil = prediksi_gambar(MODEL_CNN, gambar_array, NAMA_KELAS)

        # ---- Buat Grafik Probabilitas ----
        from utils.grafik import plot_probabilitas_prediksi
        _, nama_grafik = plot_probabilitas_prediksi(
            hasil['probabilitas'],
            hasil['kelas'],
            UPLOAD_FOLDER
        )

        # ---- Siapkan Response ----
        response = {
            'sukses': True,
            'kelas': hasil['kelas'],
            'kepercayaan': round(hasil['kepercayaan'], 2),
            'probabilitas': {
                k: round(v, 2)
                for k, v in hasil['probabilitas'].items()
            },
            'url_gambar': url_for('static', filename=f'uploads/{nama_unik}'),
            'url_grafik': url_for('static', filename=f'uploads/{nama_grafik}'),
            'pesan': f'Gambar terklasifikasi sebagai {hasil["kelas"].upper()} '
                     f'dengan kepercayaan {hasil["kepercayaan"]:.1f}%'
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({
            'sukses': False,
            'pesan': f'Error saat memproses gambar: {str(e)}'
        }), 500


# ============================================================
# ROUTE: HALAMAN HISTORY TRAINING
# ============================================================

@app.route('/history')
def halaman_history():
    """
    Menampilkan halaman riwayat training:
    - Grafik Accuracy vs Epoch
    - Grafik Loss vs Epoch
    - Confusion Matrix
    - Metrik evaluasi per kelas
    """
    # Cek apakah history ada
    ada_grafik_training = os.path.exists(
        'training_history/grafik_training.png'
    )
    ada_confusion_matrix = os.path.exists(
        'training_history/confusion_matrix.png'
    )

    # Muat confusion matrix
    matrix_data = None
    if os.path.exists('training_history/confusion_matrix.pkl'):
        with open('training_history/confusion_matrix.pkl', 'rb') as f:
            matrix_data = pickle.load(f)

    # Hitung akurasi terakhir dari history
    akurasi_terakhir = None
    loss_terakhir = None
    total_epoch = 0

    if HISTORY_TRAINING:
        if 'val_accuracy' in HISTORY_TRAINING:
            akurasi_terakhir = max(HISTORY_TRAINING['val_accuracy']) * 100
        elif 'accuracy' in HISTORY_TRAINING:
            akurasi_terakhir = HISTORY_TRAINING['accuracy'][-1] * 100

        if 'val_loss' in HISTORY_TRAINING:
            loss_terakhir = HISTORY_TRAINING['val_loss'][-1]

        if 'accuracy' in HISTORY_TRAINING:
            total_epoch = len(HISTORY_TRAINING['accuracy'])

    # Siapkan data chart untuk JavaScript
    chart_data = None
    if HISTORY_TRAINING:
        chart_data = {
            'epochs': list(range(1, total_epoch + 1)),
            'accuracy': [round(v * 100, 2)
                         for v in HISTORY_TRAINING.get('accuracy', [])],
            'val_accuracy': [round(v * 100, 2)
                             for v in HISTORY_TRAINING.get('val_accuracy', [])],
            'loss': [round(v, 4)
                     for v in HISTORY_TRAINING.get('loss', [])],
            'val_loss': [round(v, 4)
                         for v in HISTORY_TRAINING.get('val_loss', [])],
        }

    return render_template(
        'history.html',
        model_tersedia=MODEL_TERSEDIA,
        ada_grafik=ada_grafik_training,
        ada_cm=ada_confusion_matrix,
        matrix_data=matrix_data,
        nama_kelas=NAMA_KELAS,
        akurasi=akurasi_terakhir,
        loss=loss_terakhir,
        total_epoch=total_epoch,
        chart_data=chart_data
    )


# ============================================================
# ROUTE: API INFO MODEL
# ============================================================

@app.route('/api/info-model')
def api_info_model():
    """
    API endpoint yang mengembalikan informasi model.
    """
    info = {
        'model_tersedia': MODEL_TERSEDIA,
        'nama_kelas': NAMA_KELAS,
        'jumlah_kelas': len(NAMA_KELAS),
        'ukuran_input': '128x128x3'
    }

    if HISTORY_TRAINING and 'accuracy' in HISTORY_TRAINING:
        info['total_epoch'] = len(HISTORY_TRAINING['accuracy'])
        if 'val_accuracy' in HISTORY_TRAINING:
            info['akurasi_terbaik'] = f"{max(HISTORY_TRAINING['val_accuracy']) * 100:.2f}%"

    return jsonify(info)


# ============================================================
# MENJALANKAN APLIKASI
# ============================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  CNN KLASIFIKASI SAMPAH - WEB APPLICATION")
    print("=" * 60)

    # Muat model saat startup
    print("\nMemuat model CNN...")
    muat_model_global()

    print("\n🌐 Aplikasi siap! Buka di browser:")
    print("   http://localhost:5000")
    print("\nTekan Ctrl+C untuk menghentikan server.")
    print("=" * 60 + "\n")

    # Jalankan Flask (debug=False untuk produksi)
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )
