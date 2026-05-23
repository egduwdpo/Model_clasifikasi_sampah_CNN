"""
=============================================
OPERASI MATEMATIKA CNN - TANPA NUMPY
Semua dihitung manual menggunakan Python murni
Sesuai konsep yang diajarkan dosen
=============================================
"""

import math


# ============================================================
# A. OPERASI MATRIKS DASAR (Manual tanpa numpy)
# ============================================================

def buat_matriks(baris, kolom, nilai=0.0):
    """
    Membuat matriks 2D berisi nilai tertentu.
    Contoh: buat_matriks(3, 3) → matriks 3x3 berisi 0
    """
    return [[nilai for _ in range(kolom)] for _ in range(baris)]


def ukuran_matriks(matriks):
    """
    Mengembalikan (baris, kolom) dari matriks 2D.
    """
    return len(matriks), len(matriks[0])


def tampilkan_matriks(matriks, nama="Matriks"):
    """
    Mencetak matriks ke terminal (untuk debug).
    """
    print(f"\n{nama}:")
    for baris in matriks:
        print("  [" + "  ".join(f"{v:6.3f}" for v in baris) + "]")


# ============================================================
# B. KONVOLUSI 2D (Inti CNN)
# Rumus: Output(i,j) = Σ I(i+m, j+n) × K(m,n) + bias
# ============================================================

def konvolusi2d(gambar, kernel, bias=0.0, stride=1, padding=0):
    """
    Melakukan operasi konvolusi 2D secara manual.

    Parameter:
    - gambar  : matriks 2D (satu channel)
    - kernel  : filter kecil 2D (contoh: 3x3)
    - bias    : nilai bias tambahan
    - stride  : langkah gerak filter (default 1)
    - padding : jumlah padding nol di tepi gambar

    Rumus CNN:
        Output(i,j) = Σ_m Σ_n gambar(i+m, j+n) × kernel(m,n) + bias

    Return:
    - feature_map : matriks hasil konvolusi
    """
    tinggi_gambar = len(gambar)
    lebar_gambar = len(gambar[0])
    tinggi_kernel = len(kernel)
    lebar_kernel = len(kernel[0])

    # --- Tambahkan padding nol jika diperlukan ---
    if padding > 0:
        # Buat gambar baru dengan padding
        gambar_padded = buat_matriks(
            tinggi_gambar + 2 * padding,
            lebar_gambar + 2 * padding
        )
        for i in range(tinggi_gambar):
            for j in range(lebar_gambar):
                gambar_padded[i + padding][j + padding] = gambar[i][j]
        gambar = gambar_padded
        tinggi_gambar += 2 * padding
        lebar_gambar += 2 * padding

    # --- Hitung ukuran output ---
    # Rumus: output_size = (input_size - kernel_size) / stride + 1
    tinggi_output = (tinggi_gambar - tinggi_kernel) // stride + 1
    lebar_output = (lebar_gambar - lebar_kernel) // stride + 1

    # --- Buat feature map kosong ---
    feature_map = buat_matriks(tinggi_output, lebar_output)

    # --- Geser kernel di seluruh gambar ---
    for i in range(0, tinggi_output):
        for j in range(0, lebar_output):
            jumlah = 0.0
            # Kalikan setiap elemen gambar dengan kernel
            for m in range(tinggi_kernel):
                for n in range(lebar_kernel):
                    jumlah += gambar[i * stride + m][j * stride + n] * kernel[m][n]
            # Tambahkan bias
            feature_map[i][j] = jumlah + bias

    return feature_map


# ============================================================
# C. FUNGSI AKTIVASI
# ============================================================

def relu(x):
    """
    ReLU (Rectified Linear Unit).
    Rumus: f(x) = max(0, x)

    - Nilai negatif → jadi 0
    - Nilai positif → tetap
    """
    if isinstance(x, list):
        # Jika input adalah matriks 2D
        return [[max(0.0, val) for val in baris] for baris in x]
    else:
        # Jika input adalah skalar
        return max(0.0, x)


def relu_turunan(x):
    """
    Turunan ReLU untuk backpropagation.
    f'(x) = 1 jika x > 0, else 0
    """
    if isinstance(x, list):
        return [[1.0 if val > 0 else 0.0 for val in baris] for baris in x]
    else:
        return 1.0 if x > 0 else 0.0


def softmax(z):
    """
    Softmax - mengubah output menjadi probabilitas.

    Rumus: P(y_i) = e^(z_i) / Σ e^(z_j)

    Contoh output:
    Kardus  = 0.80
    Plastik = 0.10
    Kaca    = 0.03
    Kertas  = 0.04
    Logam   = 0.03

    Parameter:
    - z : list nilai output layer terakhir

    Return:
    - probabilitas : list probabilitas (jumlah = 1.0)
    """
    # Stabilitas numerik: kurangi nilai maksimum agar tidak overflow
    z_max = max(z)
    eksponen = [math.exp(nilai - z_max) for nilai in z]
    total = sum(eksponen)
    return [e / total for e in eksponen]


def sigmoid(x):
    """
    Sigmoid activation (alternatif untuk binary).
    f(x) = 1 / (1 + e^(-x))
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        # Untuk stabilitas numerik
        exp_x = math.exp(x)
        return exp_x / (1.0 + exp_x)


# ============================================================
# D. MAX POOLING
# Mengambil nilai terbesar dari area tertentu
# ============================================================

def max_pooling2d(feature_map, ukuran=2, stride=None):
    """
    Max Pooling - mengecilkan ukuran feature map.

    Contoh dari dokumen dosen:
    Input:               Output (2x2 pooling):
    [1  2  5  2]         [8  5]
    [3  8  1  0]    →    [6  9]
    [4  6  7  3]
    [2  1  5  9]

    Parameter:
    - feature_map : matriks 2D hasil konvolusi
    - ukuran      : ukuran area pooling (default 2)
    - stride      : langkah (default = ukuran)

    Return:
    - hasil_pooling : matriks yang sudah dikecilkan
    """
    if stride is None:
        stride = ukuran

    tinggi = len(feature_map)
    lebar = len(feature_map[0])

    # Hitung ukuran output
    tinggi_output = (tinggi - ukuran) // stride + 1
    lebar_output = (lebar - ukuran) // stride + 1

    hasil_pooling = buat_matriks(tinggi_output, lebar_output)

    for i in range(tinggi_output):
        for j in range(lebar_output):
            # Cari nilai maksimum dalam area ukuran x ukuran
            nilai_max = float('-inf')
            for m in range(ukuran):
                for n in range(ukuran):
                    nilai = feature_map[i * stride + m][j * stride + n]
                    if nilai > nilai_max:
                        nilai_max = nilai
            hasil_pooling[i][j] = nilai_max

    return hasil_pooling


def average_pooling2d(feature_map, ukuran=2, stride=None):
    """
    Average Pooling - mengambil rata-rata nilai dari area tertentu.
    Alternatif dari max pooling.
    """
    if stride is None:
        stride = ukuran

    tinggi = len(feature_map)
    lebar = len(feature_map[0])

    tinggi_output = (tinggi - ukuran) // stride + 1
    lebar_output = (lebar - ukuran) // stride + 1

    hasil_pooling = buat_matriks(tinggi_output, lebar_output)

    for i in range(tinggi_output):
        for j in range(lebar_output):
            total = 0.0
            for m in range(ukuran):
                for n in range(ukuran):
                    total += feature_map[i * stride + m][j * stride + n]
            hasil_pooling[i][j] = total / (ukuran * ukuran)

    return hasil_pooling


# ============================================================
# E. FLATTEN
# Mengubah matriks 2D menjadi vektor 1D
# ============================================================

def flatten(data):
    """
    Flatten - meratakan matriks menjadi vektor.

    Contoh dari dokumen:
    Input:      Output:
    [1  2]  →   [1, 2, 3, 4]
    [3  4]

    Parameter:
    - data : bisa berupa matriks 2D atau list 3D

    Return:
    - vektor 1D
    """
    vektor = []

    if isinstance(data[0], list):
        if isinstance(data[0][0], list):
            # Data 3D (tinggi × lebar × channel)
            for channel in data:
                for baris in channel:
                    for nilai in baris:
                        vektor.append(nilai)
        else:
            # Data 2D (tinggi × lebar)
            for baris in data:
                for nilai in baris:
                    vektor.append(nilai)
    else:
        # Sudah 1D
        vektor = list(data)

    return vektor


# ============================================================
# F. DENSE LAYER (Forward Pass)
# Rumus: y = Σ(w × x) + b
# ============================================================

def dense_forward(x, weights, bias):
    """
    Forward pass untuk Dense Layer.

    Rumus dari dokumen dosen:
        y = Σ(w × x) + b

    Keterangan:
    - w = weight (bobot koneksi neuron)
    - x = input
    - b = bias

    Parameter:
    - x       : vektor input 1D
    - weights : matriks bobot [output_size × input_size]
    - bias    : vektor bias [output_size]

    Return:
    - output : vektor hasil
    """
    output = []

    for i in range(len(weights)):
        # Hitung dot product: Σ(w_ij × x_j)
        jumlah = 0.0
        for j in range(len(x)):
            jumlah += weights[i][j] * x[j]
        # Tambahkan bias
        jumlah += bias[i]
        output.append(jumlah)

    return output


# ============================================================
# G. LOSS FUNCTION - Categorical Cross Entropy
# Rumus: L = -Σ y × log(ŷ)
# ============================================================

def categorical_crossentropy(y_true, y_pred, epsilon=1e-7):
    """
    Categorical Cross-Entropy Loss.

    Rumus dari dokumen dosen:
        L = -Σ y × log(ŷ)

    Keterangan:
    - y_true : label sebenarnya (one-hot vector)
    - y_pred : probabilitas prediksi model
    - epsilon : nilai kecil agar log(0) tidak terjadi

    Contoh:
    y_true = [1, 0, 0, 0, 0]  (kardus)
    y_pred = [0.8, 0.1, 0.03, 0.04, 0.03]
    loss = -( 1×log(0.8) + 0×log(0.1) + ... ) = 0.223
    """
    loss = 0.0
    for yt, yp in zip(y_true, y_pred):
        # Clip prediksi agar tidak log(0)
        yp = max(min(yp, 1.0 - epsilon), epsilon)
        loss += yt * math.log(yp)
    return -loss


def binary_crossentropy(y_true, y_pred, epsilon=1e-7):
    """
    Binary Cross-Entropy (untuk 2 kelas).
    L = -[y×log(ŷ) + (1-y)×log(1-ŷ)]
    """
    y_pred = max(min(y_pred, 1.0 - epsilon), epsilon)
    return -(y_true * math.log(y_pred) + (1 - y_true) * math.log(1 - y_pred))


def hitung_total_loss(y_true_batch, y_pred_batch):
    """
    Menghitung rata-rata loss dari seluruh batch data.

    Parameter:
    - y_true_batch : list label one-hot [batch × kelas]
    - y_pred_batch : list probabilitas prediksi [batch × kelas]

    Return:
    - rata-rata loss
    """
    total = 0.0
    for yt, yp in zip(y_true_batch, y_pred_batch):
        total += categorical_crossentropy(yt, yp)
    return total / len(y_true_batch)


# ============================================================
# H. AKURASI
# Rumus: Accuracy = Prediksi Benar / Total Data
# ============================================================

def hitung_akurasi(y_true, y_pred):
    """
    Menghitung akurasi klasifikasi.

    Rumus dari dokumen dosen:
        Accuracy = Prediksi Benar / Total Data

    Contoh:
    - benar = 90
    - total = 100
    - Accuracy = 90%

    Parameter:
    - y_true : list indeks kelas sebenarnya
    - y_pred : list indeks kelas yang diprediksi

    Return:
    - akurasi antara 0.0 sampai 1.0
    """
    if len(y_true) == 0:
        return 0.0

    benar = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            benar += 1

    return benar / len(y_true)


# ============================================================
# I. CONFUSION MATRIX
# ============================================================

def confusion_matrix(y_true, y_pred, n_kelas):
    """
    Membuat Confusion Matrix secara manual.

    Contoh dari dokumen dosen:
              Prediksi
              Kardus  Plastik
    Aktual:
    Kardus  [  20       2  ]
    Plastik [   1      18  ]

    Parameter:
    - y_true  : list indeks kelas sebenarnya
    - y_pred  : list indeks kelas yang diprediksi
    - n_kelas : jumlah kelas (5 untuk sampah)

    Return:
    - matrix [n_kelas × n_kelas]
    """
    # Inisialisasi matrix dengan nol
    matrix = buat_matriks(n_kelas, n_kelas, 0)

    for yt, yp in zip(y_true, y_pred):
        # Baris = kelas asli, Kolom = kelas prediksi
        matrix[yt][yp] += 1

    return matrix


def precision_per_kelas(matrix, kelas_idx):
    """
    Precision = TP / (TP + FP)
    Seberapa tepat model saat memprediksi kelas tertentu.
    """
    tp = matrix[kelas_idx][kelas_idx]
    fp = sum(matrix[i][kelas_idx] for i in range(len(matrix))) - tp

    if (tp + fp) == 0:
        return 0.0
    return tp / (tp + fp)


def recall_per_kelas(matrix, kelas_idx):
    """
    Recall = TP / (TP + FN)
    Seberapa lengkap model menangkap kelas tertentu.
    """
    tp = matrix[kelas_idx][kelas_idx]
    fn = sum(matrix[kelas_idx]) - tp

    if (tp + fn) == 0:
        return 0.0
    return tp / (tp + fn)


def f1_score_per_kelas(matrix, kelas_idx):
    """
    F1 Score = 2 × (Precision × Recall) / (Precision + Recall)
    Keseimbangan antara precision dan recall.
    """
    p = precision_per_kelas(matrix, kelas_idx)
    r = recall_per_kelas(matrix, kelas_idx)

    if (p + r) == 0:
        return 0.0
    return 2 * p * r / (p + r)


def ringkasan_metrik(y_true, y_pred, nama_kelas):
    """
    Mencetak ringkasan semua metrik evaluasi.

    Return:
    - dict berisi semua metrik
    """
    n_kelas = len(nama_kelas)
    matrix = confusion_matrix(y_true, y_pred, n_kelas)
    akurasi = hitung_akurasi(y_true, y_pred)

    hasil = {
        'akurasi': akurasi,
        'confusion_matrix': matrix,
        'per_kelas': {}
    }

    print(f"\n{'=' * 50}")
    print(f"RINGKASAN EVALUASI MODEL")
    print(f"{'=' * 50}")
    print(f"Akurasi Total: {akurasi * 100:.2f}%")
    print(f"\n{'Kelas':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10}")
    print("-" * 44)

    for i, nama in enumerate(nama_kelas):
        p = precision_per_kelas(matrix, i)
        r = recall_per_kelas(matrix, i)
        f1 = f1_score_per_kelas(matrix, i)
        hasil['per_kelas'][nama] = {'precision': p, 'recall': r, 'f1': f1}
        print(f"{nama:<12} {p * 100:>9.2f}% {r * 100:>9.2f}% {f1 * 100:>9.2f}%")

    print(f"\nConfusion Matrix:")
    print(f"{'':>10}", end="")
    for nama in nama_kelas:
        print(f"{nama[:6]:>8}", end="")
    print()
    for i, nama in enumerate(nama_kelas):
        print(f"{nama[:10]:>10}", end="")
        for j in range(n_kelas):
            print(f"{matrix[i][j]:>8}", end="")
        print()

    return hasil


# ============================================================
# J. GRADIENT DESCENT (Update Weight)
# Rumus: w_baru = w_lama - α × ∂L/∂w
# ============================================================

def update_weight_gradient_descent(weight, gradient, learning_rate):
    """
    Update weight menggunakan Gradient Descent.

    Rumus dari dokumen dosen:
        w_baru = w_lama - α × (∂L/∂w)

    Keterangan:
    - α (learning_rate) : seberapa besar langkah update
    - L : loss function
    - w : weight yang diperbarui

    Parameter:
    - weight        : nilai weight saat ini
    - gradient      : turunan parsial loss terhadap weight
    - learning_rate : ukuran langkah

    Return:
    - weight baru
    """
    if isinstance(weight, list):
        if isinstance(weight[0], list):
            # Matriks 2D
            return [
                [weight[i][j] - learning_rate * gradient[i][j]
                 for j in range(len(weight[i]))]
                for i in range(len(weight))
            ]
        else:
            # Vektor 1D
            return [weight[i] - learning_rate * gradient[i]
                    for i in range(len(weight))]
    else:
        # Skalar
        return weight - learning_rate * gradient


# ============================================================
# K. NORMALISASI PIXEL
# ============================================================

def normalisasi_pixel(gambar_list):
    """
    Normalisasi nilai pixel dari [0, 255] menjadi [0.0, 1.0].

    Rumus: pixel_normal = pixel / 255.0

    Ini penting agar:
    - training lebih stabil
    - gradient tidak terlalu besar
    - konvergensi lebih cepat

    Parameter:
    - gambar_list : list pixel [0-255]

    Return:
    - list pixel [0.0-1.0]
    """
    return [pixel / 255.0 for pixel in gambar_list]


def denormalisasi_pixel(gambar_list):
    """
    Mengembalikan pixel dari [0.0, 1.0] ke [0, 255].
    """
    return [int(pixel * 255) for pixel in gambar_list]


# ============================================================
# DEMO - Jalankan untuk membuktikan matematika bekerja
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("DEMONSTRASI MATEMATIKA CNN TANPA NUMPY")
    print("=" * 60)

    # --- Demo Konvolusi ---
    print("\n--- Demo Konvolusi 2D ---")
    gambar_demo = [
        [12, 45, 78, 20],
        [90, 34, 11, 55],
        [56, 88, 23, 40],
        [15, 67, 91, 30]
    ]

    kernel_demo = [
        [1,  0, -1],
        [1,  0, -1],
        [1,  0, -1]
    ]
    tampilkan_matriks(gambar_demo, "Gambar Input")
    tampilkan_matriks(kernel_demo, "Kernel Filter")

    hasil_conv = konvolusi2d(gambar_demo, kernel_demo)
    tampilkan_matriks(hasil_conv, "Feature Map (hasil konvolusi)")

    # --- Demo ReLU ---
    print("\n--- Demo ReLU ---")
    hasil_relu = relu(hasil_conv)
    tampilkan_matriks(hasil_relu, "Setelah ReLU (nilai negatif jadi 0)")

    # --- Demo Max Pooling ---
    print("\n--- Demo Max Pooling 2x2 ---")
    gambar_pool = [
        [1, 2, 5, 2],
        [3, 8, 1, 0],
        [4, 6, 7, 3],
        [2, 1, 5, 9]
    ]
    tampilkan_matriks(gambar_pool, "Sebelum Pooling")
    hasil_pool = max_pooling2d(gambar_pool, ukuran=2)
    tampilkan_matriks(hasil_pool, "Setelah Max Pooling 2x2")

    # --- Demo Flatten ---
    print("\n--- Demo Flatten ---")
    matriks_2d = [[1, 2], [3, 4]]
    vektor = flatten(matriks_2d)
    print(f"Matriks 2x2: {matriks_2d} → Vektor: {vektor}")

    # --- Demo Softmax ---
    print("\n--- Demo Softmax ---")
    output_mentah = [2.1, 0.5, -0.3, 0.8, -1.0]
    prob = softmax(output_mentah)
    nama_kelas = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']
    print("Output Softmax:")
    for nama, p in zip(nama_kelas, prob):
        print(f"  {nama:<10} = {p:.4f} ({p * 100:.2f}%)")
    print(f"  Total probabilitas = {sum(prob):.4f}")

    # --- Demo Cross Entropy ---
    print("\n--- Demo Cross Entropy Loss ---")
    y_true = [1, 0, 0, 0, 0]  # Kardus
    y_pred = prob
    loss = categorical_crossentropy(y_true, y_pred)
    print(f"y_true = {y_true} (Kardus)")
    print(f"y_pred = {[f'{p:.3f}' for p in y_pred]}")
    print(f"Loss   = {loss:.4f}")

    # --- Demo Accuracy ---
    print("\n--- Demo Akurasi ---")
    prediksi_benar = [0, 1, 2, 3, 4, 0, 1, 2]
    prediksi_model = [0, 1, 2, 3, 4, 0, 0, 2]  # 1 salah
    akurasi = hitung_akurasi(prediksi_benar, prediksi_model)
    print(f"Akurasi: {akurasi * 100:.2f}%")

    # --- Demo Confusion Matrix ---
    print("\n--- Demo Confusion Matrix ---")
    ringkasan_metrik(prediksi_benar, prediksi_model, nama_kelas)
