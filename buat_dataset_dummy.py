"""
=============================================
BUAT_DATASET_DUMMY.PY
Script untuk membuat dataset dummy (gambar warna acak)
HANYA untuk uji coba struktur & alur program.
Ganti dengan gambar sampah asli untuk training sesungguhnya!

Cara pakai:
  python buat_dataset_dummy.py
=============================================
"""

import os
import random
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# KONFIGURASI
# ============================================================
NAMA_KELAS = ['kardus', 'plastik', 'kaca', 'kertas', 'logam']

# Jumlah gambar dummy per kelas
JUMLAH_TRAIN = 30   # gambar per kelas di training
JUMLAH_VAL = 10     # gambar per kelas di validasi

UKURAN_GAMBAR = (128, 128)

# Warna dominan per kelas (supaya CNN bisa belajar pola minimal)
WARNA_KELAS = {
    'kardus': [(139, 90, 43), (160, 110, 60), (180, 130, 80)],    # Cokelat
    'plastik': [(30, 144, 255), (70, 170, 255), (100, 200, 255)],  # Biru
    'kaca': [(150, 220, 200), (170, 235, 215), (190, 245, 230)],   # Hijau muda
    'kertas': [(245, 235, 200), (255, 245, 210), (240, 230, 195)], # Krem
    'logam': [(150, 150, 160), (170, 170, 180), (190, 190, 200)],  # Abu
}


def buat_gambar_dummy(kelas, ukuran=UKURAN_GAMBAR):
    """
    Membuat satu gambar dummy dengan warna khas kelas tersebut.
    Gambar ini hanya untuk uji coba, bukan data nyata!

    Fitur yang ditambahkan:
    - Warna latar khas per kelas
    - Noise/tekstur acak
    - Label teks di gambar
    """
    # Ambil warna khas kelas secara acak
    warna_base = random.choice(WARNA_KELAS[kelas])
    r_base, g_base, b_base = warna_base

    # Buat gambar dengan warna dasar + variasi acak
    pixels = []
    for _ in range(ukuran[0] * ukuran[1]):
        # Tambahkan noise kecil agar lebih realistis
        noise = random.randint(-25, 25)
        r = max(0, min(255, r_base + noise))
        g = max(0, min(255, g_base + noise))
        b = max(0, min(255, b_base + noise))
        pixels.append((r, g, b))

    # Buat gambar dari pixels
    gambar = Image.new('RGB', ukuran)
    gambar.putdata(pixels)

    # Tambahkan beberapa bentuk acak (simulasi tekstur)
    draw = ImageDraw.Draw(gambar)
    for _ in range(random.randint(3, 8)):
        x1 = random.randint(0, ukuran[0] - 20)
        y1 = random.randint(0, ukuran[1] - 20)
        x2 = x1 + random.randint(10, 40)
        y2 = y1 + random.randint(10, 40)
        x2 = min(x2, ukuran[0])
        y2 = min(y2, ukuran[1])

        # Warna bentuk agak berbeda dari latar
        warna_bentuk = (
            max(0, min(255, r_base + random.randint(-50, 50))),
            max(0, min(255, g_base + random.randint(-50, 50))),
            max(0, min(255, b_base + random.randint(-50, 50)))
        )

        jenis = random.choice(['rectangle', 'ellipse'])
        if jenis == 'rectangle':
            draw.rectangle([x1, y1, x2, y2], fill=warna_bentuk)
        else:
            draw.ellipse([x1, y1, x2, y2], fill=warna_bentuk)

    # Tulis nama kelas di gambar (pojok atas)
    try:
        draw.text((4, 4), kelas[:4].upper(), fill=(255, 255, 255))
    except Exception:
        pass  # Skip jika font tidak tersedia

    return gambar


def buat_semua_dataset():
    """
    Membuat seluruh struktur dataset dummy.
    """
    print("=" * 55)
    print("  MEMBUAT DATASET DUMMY untuk Uji Coba")
    print("=" * 55)
    print("\n⚠️  PERHATIAN: Ini hanya gambar dummy!")
    print("   Ganti dengan foto sampah asli untuk hasil nyata!\n")

    total_dibuat = 0

    for split in ['train', 'val']:
        jumlah = JUMLAH_TRAIN if split == 'train' else JUMLAH_VAL

        for kelas in NAMA_KELAS:
            # Buat folder jika belum ada
            folder = os.path.join('dataset', split, kelas)
            os.makedirs(folder, exist_ok=True)

            # Buat gambar dummy
            for i in range(jumlah):
                gambar = buat_gambar_dummy(kelas)
                nama_file = f'{kelas}_{split}_{i + 1:03d}.jpg'
                path_file = os.path.join(folder, nama_file)
                gambar.save(path_file, 'JPEG', quality=85)
                total_dibuat += 1

            print(f"  ✓ {split}/{kelas}: {jumlah} gambar dibuat")

    print(f"\nTotal gambar dibuat: {total_dibuat}")
    print("\nStruktur dataset:")
    print("dataset/")
    for split in ['train', 'val']:
        print(f"├── {split}/")
        for kelas in NAMA_KELAS:
            jumlah = JUMLAH_TRAIN if split == 'train' else JUMLAH_VAL
            print(f"│   ├── {kelas}/  ({jumlah} gambar dummy)")

    print("\n" + "=" * 55)
    print("  Selanjutnya: python train.py")
    print("=" * 55)


if __name__ == "__main__":
    buat_semua_dataset()
