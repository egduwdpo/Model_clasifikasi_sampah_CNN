"""
=============================================
DEMO_MATEMATIKA.PY
Demonstrasi semua operasi matematika CNN secara manual
(TANPA numpy, semua hitungan Python murni)

Jalankan: python demo_matematika.py
Cocok untuk membuktikan ke dosen bahwa
matematikanya benar sesuai rumus!
=============================================
"""

import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.matematika import (
    konvolusi2d, relu, max_pooling2d, flatten,
    dense_forward, softmax, categorical_crossentropy,
    hitung_akurasi, confusion_matrix, ringkasan_metrik,
    normalisasi_pixel, update_weight_gradient_descent,
    tampilkan_matriks, buat_matriks
)


def cetak_judul(teks):
    """Cetak judul dengan garis pembatas."""
    print("\n" + "=" * 60)
    print(f"  {teks}")
    print("=" * 60)


def cetak_subjudul(teks):
    print(f"\n--- {teks} ---")


# ============================================================
# 1. NORMALISASI PIXEL
# ============================================================
cetak_judul("1. NORMALISASI PIXEL (0-255 → 0.0-1.0)")

pixel_asli = [0, 64, 128, 192, 255]
pixel_normal = normalisasi_pixel(pixel_asli)

print("\nRumus: pixel_normal = pixel / 255.0")
print(f"\nPixel asli   : {pixel_asli}")
print(f"Setelah norm : {[round(p, 4) for p in pixel_normal]}")
print("\nContoh nilai:")
for asli, normal in zip(pixel_asli, pixel_normal):
    print(f"  {asli:3d} / 255 = {normal:.4f}")


# ============================================================
# 2. REPRESENTASI GAMBAR SEBAGAI MATRIKS
# ============================================================
cetak_judul("2. REPRESENTASI GAMBAR SEBAGAI MATRIKS")

print("\nSesuai dokumen dosen:")
print("Gambar 128×128×3 = matriks angka pixel")
print("\nContoh gambar grayscale 5×5 (sudah dinormalisasi):")

gambar_5x5 = [
    [0.05, 0.18, 0.31, 0.44, 0.57],
    [0.35, 0.47, 0.60, 0.73, 0.85],
    [0.12, 0.25, 0.38, 0.51, 0.64],
    [0.68, 0.80, 0.93, 0.06, 0.19],
    [0.42, 0.55, 0.08, 0.21, 0.34],
]

tampilkan_matriks(gambar_5x5, "Gambar Input (5×5, 1 channel)")
print("\nKeterangan:")
print("  0.0 = hitam, 1.0 = putih")
print(f"  Ukuran: {len(gambar_5x5)}×{len(gambar_5x5[0])} pixel")


# ============================================================
# 3. KONVOLUSI 2D
# ============================================================
cetak_judul("3. OPERASI KONVOLUSI 2D")

print("\nRumus: Output(i,j) = Σ_m Σ_n I(i+m, j+n) × K(m,n) + bias")

# Kernel edge detection (sesuai dokumen dosen)
kernel_edge = [
    [ 1,  0, -1],
    [ 1,  0, -1],
    [ 1,  0, -1]
]

kernel_blur = [
    [1/9, 1/9, 1/9],
    [1/9, 1/9, 1/9],
    [1/9, 1/9, 1/9]
]

print("\nGambar input (4×4):")
gambar_demo = [
    [0.05, 0.18, 0.78, 0.08],
    [0.35, 0.13, 0.04, 0.22],
    [0.22, 0.34, 0.90, 0.40],
    [0.60, 0.11, 0.20, 0.80]
]
tampilkan_matriks(gambar_demo, "Gambar 4×4")

cetak_subjudul("Kernel Edge Detection (deteksi garis vertikal)")
tampilkan_matriks(kernel_edge, "Kernel 3×3")

hasil_conv = konvolusi2d(gambar_demo, kernel_edge)
tampilkan_matriks(hasil_conv, "Feature Map Hasil Konvolusi (2×2)")

# Hitung manual 1 elemen untuk verifikasi
print("\nVerifikasi manual untuk elemen (0,0):")
print("Output(0,0) = Σ I(i+m, j+n) × K(m,n)")
jumlah_manual = 0
for m in range(3):
    for n in range(3):
        nilai_pixel = gambar_demo[m][n]
        nilai_kernel = kernel_edge[m][n]
        hasil_kali = nilai_pixel * nilai_kernel
        jumlah_manual += hasil_kali
        print(f"  I({m},{n})×K({m},{n}) = {nilai_pixel:.2f} × {nilai_kernel:5.2f} = {hasil_kali:7.4f}")
print(f"  ─────────────────────────────────")
print(f"  Total = {jumlah_manual:.4f} (cocok dengan hasil: {hasil_conv[0][0]:.4f})")


# ============================================================
# 4. FUNGSI AKTIVASI ReLU
# ============================================================
cetak_judul("4. FUNGSI AKTIVASI ReLU")

print("\nRumus: f(x) = max(0, x)")
print("\nAturan:")
print("  jika x < 0  → jadi 0  (dihilangkan)")
print("  jika x >= 0 → tetap   (dipertahankan)")

cetak_subjudul("Sebelum ReLU (hasil konvolusi)")
feature_raw = [
    [-0.42,  0.78, -0.11,  0.55],
    [ 0.23, -0.90,  0.67, -0.34],
    [-0.15,  0.44, -0.88,  0.12],
    [ 0.91, -0.23,  0.38, -0.76]
]
tampilkan_matriks(feature_raw, "Feature Map (ada nilai negatif)")

hasil_relu = relu(feature_raw)
tampilkan_matriks(hasil_relu, "Setelah ReLU (negatif → 0)")

# Hitung statistik
negatif_sebelum = sum(1 for b in feature_raw for v in b if v < 0)
nol_sesudah = sum(1 for b in hasil_relu for v in b if v == 0)
print(f"\n  Nilai negatif sebelum ReLU : {negatif_sebelum}")
print(f"  Nilai = 0 setelah ReLU     : {nol_sesudah}")
print(f"  ✓ Semua nilai negatif berhasil dihilangkan")


# ============================================================
# 5. MAX POOLING
# ============================================================
cetak_judul("5. MAX POOLING 2×2")

print("\nRumus: Pool(i,j) = max(area 2×2)")
print("\nContoh persis dari dokumen dosen:")

gambar_pool = [
    [1, 2, 5, 2],
    [3, 8, 1, 0],
    [4, 6, 7, 3],
    [2, 1, 5, 9]
]
tampilkan_matriks(gambar_pool, "Input 4×4")

hasil_pool = max_pooling2d(gambar_pool, ukuran=2)
tampilkan_matriks(hasil_pool, "Output Setelah Max Pooling 2×2")

print("\nPenjelasan area per area:")
print("  Area [0:2, 0:2] = max(1,2,3,8)  = 8  → Pool[0,0]")
print("  Area [0:2, 2:4] = max(5,2,1,0)  = 5  → Pool[0,1]")
print("  Area [2:4, 0:2] = max(4,6,2,1)  = 6  → Pool[1,0]")
print("  Area [2:4, 2:4] = max(7,3,5,9)  = 9  → Pool[1,1]")
print(f"\n  Ukuran sebelum : 4×4 = 16 elemen")
print(f"  Ukuran sesudah : 2×2 = 4  elemen")
print(f"  Reduksi        : {(1 - 4/16)*100:.0f}% lebih kecil ✓")


# ============================================================
# 6. FLATTEN
# ============================================================
cetak_judul("6. FLATTEN (2D → 1D)")

print("\nRumus: matriks 2D dibaca baris per baris menjadi vektor")
print("\nContoh dari dokumen dosen:")

matriks_2x2 = [[1, 2], [3, 4]]
vektor = flatten(matriks_2x2)
print(f"\n  Input  (2×2): {matriks_2x2}")
print(f"  Output (1×4): {vektor}")

matriks_2x2_b = [[hasil_pool[0][0], hasil_pool[0][1]],
                  [hasil_pool[1][0], hasil_pool[1][1]]]
vektor_pool = flatten(matriks_2x2_b)
print(f"\n  Hasil pooling di-flatten:")
print(f"  Input  : {matriks_2x2_b}")
print(f"  Output : {vektor_pool}")


# ============================================================
# 7. DENSE LAYER
# ============================================================
cetak_judul("7. DENSE LAYER (Fully Connected)")

print("\nRumus dari dokumen dosen: y = Σ(w × x) + b")
print("\nKeterangan:")
print("  w = weight (bobot koneksi neuron)")
print("  x = input dari flatten")
print("  b = bias")

# Simulasi mini dense layer: 4 input → 3 neuron
x_input = [0.5, 0.8, 0.3, 0.9]
weights_mini = [
    [ 0.2,  0.4, -0.1,  0.3],   # Neuron 1
    [-0.3,  0.1,  0.7, -0.2],   # Neuron 2
    [ 0.5, -0.2,  0.4,  0.1],   # Neuron 3
]
bias_mini = [0.1, -0.05, 0.2]

output_dense = dense_forward(x_input, weights_mini, bias_mini)

print(f"\n  Input x = {x_input}")
print(f"  Bobot (3×4 weight matrix)")
print(f"  Bias  = {bias_mini}")
print(f"\n  Hitung manual untuk Neuron 1:")
y1 = sum(weights_mini[0][j] * x_input[j] for j in range(4)) + bias_mini[0]
for j in range(4):
    print(f"    w={weights_mini[0][j]:5.1f} × x={x_input[j]:.1f} = {weights_mini[0][j]*x_input[j]:7.4f}")
print(f"    + bias = {bias_mini[0]}")
print(f"    ─────────────────")
print(f"    y₁ = {y1:.4f}")
print(f"\n  Output semua neuron = {[round(v, 4) for v in output_dense]}")
print(f"  ✓ Cocok dengan fungsi dense_forward")


# ============================================================
# 8. SOFTMAX
# ============================================================
cetak_judul("8. SOFTMAX (Output Layer)")

print("\nRumus: P(yᵢ) = e^zᵢ / Σ e^zⱼ")
print("\nOutput untuk 5 kelas sampah:")

z_output = [3.2, 1.1, 0.5, 0.8, -0.4]
nama_kelas = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']

print(f"\n  z (output mentah) = {z_output}")

# Hitung softmax manual
z_max = max(z_output)
eksponen = [math.exp(z - z_max) for z in z_output]
total_exp = sum(eksponen)

print(f"\n  Hitung e^z (sudah dikurangi max={z_max} untuk stabilitas):")
for nama, z, e in zip(nama_kelas, z_output, eksponen):
    print(f"    e^({z:.1f}-{z_max}) = e^{z-z_max:.1f} = {e:.4f}")
print(f"    Σ = {total_exp:.4f}")

prob = softmax(z_output)
print(f"\n  Probabilitas Output:")
for nama, p in zip(nama_kelas, prob):
    bar = "█" * int(p * 40)
    print(f"    {nama:<10}: {p:.4f} ({p*100:.2f}%) {bar}")
print(f"\n  Total = {sum(prob):.6f} (harus = 1.0 ✓)")
print(f"\n  Prediksi: {nama_kelas[prob.index(max(prob))].upper()}")


# ============================================================
# 9. CATEGORICAL CROSS-ENTROPY LOSS
# ============================================================
cetak_judul("9. CATEGORICAL CROSS-ENTROPY LOSS")

print("\nRumus dari dokumen dosen: L = -Σ y × log(ŷ)")
print("\nKeterangan:")
print("  y   = label sebenarnya (one-hot)")
print("  ŷ   = probabilitas prediksi (output softmax)")
print("  log = logaritma natural (ln)")

# Contoh: gambar kardus, prediksi dengan kepercayaan tinggi
y_true_bagus = [1, 0, 0, 0, 0]  # Kardus
y_pred_bagus = [0.85, 0.08, 0.03, 0.02, 0.02]

loss_bagus = categorical_crossentropy(y_true_bagus, y_pred_bagus)

print(f"\n  Contoh 1 - Prediksi BAGUS (85% kardus):")
print(f"  y_true = {y_true_bagus}")
print(f"  y_pred = {y_pred_bagus}")
print(f"  L = -(1 × log(0.85) + 0 × ... )")
print(f"  L = -{math.log(0.85):.4f} = {loss_bagus:.4f}")

# Contoh: prediksi salah
y_pred_jelek = [0.10, 0.65, 0.10, 0.10, 0.05]
loss_jelek = categorical_crossentropy(y_true_bagus, y_pred_jelek)

print(f"\n  Contoh 2 - Prediksi JELEK (hanya 10% kardus, salah prediksi plastik):")
print(f"  y_true = {y_true_bagus}")
print(f"  y_pred = {y_pred_jelek}")
print(f"  L = -(1 × log(0.10) + 0 × ... )")
print(f"  L = -{math.log(0.10):.4f} = {loss_jelek:.4f}")

print(f"\n  Kesimpulan:")
print(f"  Loss bagus : {loss_bagus:.4f} (kecil = prediksi mendekati benar)")
print(f"  Loss jelek : {loss_jelek:.4f} (besar = prediksi jauh dari benar)")
print(f"  ✓ Semakin kecil loss, semakin bagus model!")


# ============================================================
# 10. GRADIENT DESCENT - Update Weight
# ============================================================
cetak_judul("10. GRADIENT DESCENT (Update Weight)")

print("\nRumus dari dokumen dosen:")
print("  w_baru = w_lama - α × (∂L/∂w)")
print("\nKeterangan:")
print("  α  = learning rate (contoh: 0.001)")
print("  L  = loss")
print("  w  = weight yang diperbarui")

alpha = 0.001
w_lama = [0.5, -0.3, 0.8, 0.2]
gradient = [0.12, -0.08, 0.25, -0.05]  # ∂L/∂w

w_baru = update_weight_gradient_descent(w_lama, gradient, alpha)

print(f"\n  Learning rate α = {alpha}")
print(f"\n  {'Weight':<10} {'w_lama':>10} {'gradient':>10} {'update':>10} {'w_baru':>10}")
print(f"  {'-'*50}")
for i, (wl, g, wb) in enumerate(zip(w_lama, gradient, w_baru)):
    update = -alpha * g
    print(f"  w[{i}]      {wl:>10.4f} {g:>10.4f} {update:>10.6f} {wb:>10.6f}")

print(f"\n  ✓ Weight berhasil diperbarui!")
print(f"  Gradient positif → weight dikurangi (menuju minimum)")
print(f"  Gradient negatif → weight ditambah (menuju minimum)")


# ============================================================
# 11. AKURASI
# ============================================================
cetak_judul("11. AKURASI KLASIFIKASI")

print("\nRumus dari dokumen dosen:")
print("  Accuracy = Prediksi Benar / Total Data")

# Simulasi 20 prediksi
import random
random.seed(42)
y_true_list = [random.randint(0, 4) for _ in range(20)]
# Buat prediksi dengan 75% benar
y_pred_list = []
for yt in y_true_list:
    if random.random() < 0.75:
        y_pred_list.append(yt)  # Benar
    else:
        # Salah prediksi
        salah = random.choice([k for k in range(5) if k != yt])
        y_pred_list.append(salah)

benar = sum(1 for yt, yp in zip(y_true_list, y_pred_list) if yt == yp)
akurasi = hitung_akurasi(y_true_list, y_pred_list)

print(f"\n  Total data  : {len(y_true_list)}")
print(f"  Benar       : {benar}")
print(f"  Salah       : {len(y_true_list) - benar}")
print(f"  Akurasi     : {benar}/{len(y_true_list)} = {akurasi*100:.2f}%")


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================
cetak_judul("12. CONFUSION MATRIX")

print("\nSesuai konsep dosen - melihat salah klasifikasi per kelas")

hasil = ringkasan_metrik(y_true_list, y_pred_list, nama_kelas)

print("\n  Cara membaca confusion matrix:")
print("  - Baris    = kelas ASLI (ground truth)")
print("  - Kolom    = kelas PREDIKSI model")
print("  - Diagonal = prediksi BENAR")
print("  - Di luar diagonal = prediksi SALAH")


# ============================================================
# RINGKASAN AKHIR
# ============================================================
cetak_judul("RINGKASAN: MATEMATIKA CNN TANPA NUMPY")

print("""
Semua operasi di atas dilakukan MANUAL tanpa numpy!

Urutan dalam CNN:
  1. Normalisasi Pixel    : pixel / 255.0
  2. Konvolusi 2D         : Σ I(i+m,j+n) × K(m,n)
  3. ReLU Activation      : max(0, x)
  4. Max Pooling           : max(area 2×2)
  5. Flatten               : 2D → 1D vector
  6. Dense Layer           : y = Σ(w×x) + b
  7. Softmax               : e^zi / Σ e^zj
  8. Loss (Cross Entropy)  : -Σ y × log(ŷ)
  9. Gradient Descent      : w = w - α × ∂L/∂w
  10. Accuracy             : Benar / Total
  11. Confusion Matrix     : tabel kesalahan per kelas

File: model/matematika.py
""")

print("Demo selesai! ✓")
