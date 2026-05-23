/**
 * MAIN.JS - Logika UI Upload & Prediksi
 * Menangani: drag & drop, preview, upload, tampil hasil
 */

// ---- Ambil semua elemen HTML yang dibutuhkan ----
const dropZone = document.getElementById('dropZone');
const dropZoneIsi = document.getElementById('dropZoneIsi');
const previewWrapper = document.getElementById('previewWrapper');
const previewGambar = document.getElementById('previewGambar');
const inputFile = document.getElementById('inputFile');
const btnGanti = document.getElementById('btnGanti');
const btnPrediksi = document.getElementById('btnPrediksi');
const loading = document.getElementById('loading');
const alertError = document.getElementById('alertError');
const hasilCard = document.getElementById('hasilCard');
const fileInfo = document.getElementById('fileInfo');
const namaFile = document.getElementById('namaFile');
const ukuranFile = document.getElementById('ukuranFile');

// Elemen hasil prediksi
const prediksiNama = document.getElementById('prediksiNama');
const prediksiIcon = document.getElementById('prediksiIcon');
const kepercayaanNilai = document.getElementById('kepercayaanNilai');
const tabelBody = document.getElementById('tabelBody');

// Icon untuk setiap kelas sampah
const ICON_KELAS = {
    'kardus': '📦',
    'plastik': '🧴',
    'kaca': '🍶',
    'kertas': '📄',
    'logam': '🔩'
};

// Variabel untuk menyimpan file yang dipilih
let fileDipilih = null;
let chartInstance = null;  // Referensi ke Chart.js


// ============================================================
// DRAG & DROP
// ============================================================

// Saat file di-drag masuk ke drop zone
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

// Saat file drag keluar dari drop zone
dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

// Saat file di-drop ke drop zone
dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        prosesFileDipilih(files[0]);
    }
});

// Klik drop zone → buka dialog file
dropZone.addEventListener('click', (e) => {
    // Jangan buka dialog jika klik tombol "Ganti"
    if (e.target === btnGanti) return;
    inputFile.click();
});

// File dipilih dari dialog
inputFile.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        prosesFileDipilih(e.target.files[0]);
    }
});

// Tombol "Ganti Gambar"
btnGanti.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUI();
    inputFile.click();
});


// ============================================================
// PROSES FILE YANG DIPILIH
// ============================================================

function prosesFileDipilih(file) {
    // Validasi tipe file
    const tipeValid = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];
    if (!tipeValid.includes(file.type)) {
        tampilkanError('Format file tidak didukung. Gunakan JPG, PNG, BMP, atau WEBP.');
        return;
    }

    // Validasi ukuran (maks 10MB)
    const MAKS_MB = 10;
    if (file.size > MAKS_MB * 1024 * 1024) {
        tampilkanError(`Ukuran file terlalu besar. Maks ${MAKS_MB}MB.`);
        return;
    }

    // Simpan referensi file
    fileDipilih = file;

    // Tampilkan info file
    namaFile.textContent = file.name;
    ukuranFile.textContent = formatUkuran(file.size);
    fileInfo.style.display = 'flex';

    // Buat preview gambar menggunakan FileReader
    const reader = new FileReader();
    reader.onload = (e) => {
        previewGambar.src = e.target.result;
        // Sembunyikan drop zone, tampilkan preview
        dropZoneIsi.style.display = 'none';
        previewWrapper.style.display = 'block';
    };
    reader.readAsDataURL(file);

    // Aktifkan tombol prediksi
    btnPrediksi.disabled = false;

    // Reset error & hasil sebelumnya
    sembunyikanError();
    hasilCard.style.display = 'none';
}


// ============================================================
// TOMBOL PREDIKSI - Kirim ke Server
// ============================================================

btnPrediksi.addEventListener('click', async () => {
    if (!fileDipilih) return;

    // Tampilkan loading, sembunyikan tombol
    btnPrediksi.style.display = 'none';
    loading.style.display = 'block';
    sembunyikanError();
    hasilCard.style.display = 'none';

    try {
        // Buat FormData untuk dikirim ke Flask
        const formData = new FormData();
        formData.append('gambar', fileDipilih);

        // Kirim request ke endpoint /prediksi
        const response = await fetch('/prediksi', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.sukses) {
            // Tampilkan hasil prediksi
            tampilkanHasil(data);
        } else {
            tampilkanError(data.pesan || 'Terjadi kesalahan saat prediksi.');
        }

    } catch (err) {
        tampilkanError('Gagal terhubung ke server. Pastikan app.py berjalan.');
        console.error('Error prediksi:', err);
    } finally {
        // Sembunyikan loading, tampilkan tombol lagi
        loading.style.display = 'none';
        btnPrediksi.style.display = 'block';
    }
});


// ============================================================
// TAMPILKAN HASIL PREDIKSI
// ============================================================

function tampilkanHasil(data) {
    // Tampilkan card hasil
    hasilCard.style.display = 'block';

    // --- Nama kelas & icon ---
    const kelas = data.kelas;
    prediksiNama.textContent = kelas.charAt(0).toUpperCase() + kelas.slice(1);
    prediksiIcon.textContent = ICON_KELAS[kelas] || '♻️';

    // --- Tingkat kepercayaan ---
    kepercayaanNilai.textContent = `${data.kepercayaan.toFixed(1)}%`;

    // Highlight kelas yang diprediksi di kelas-grid
    document.querySelectorAll('.kelas-card').forEach(card => {
        card.classList.remove('aktif');
        if (card.dataset.kelas === kelas) {
            card.classList.add('aktif');
        }
    });

    // --- Grafik probabilitas (Chart.js) ---
    buatChartProbabilitas(data.probabilitas, kelas);

    // --- Tabel detail probabilitas ---
    tabelBody.innerHTML = '';
    const sortedEntries = Object.entries(data.probabilitas)
        .sort((a, b) => b[1] - a[1]);  // Urutkan dari besar ke kecil

    sortedEntries.forEach(([namaKelas, prob]) => {
        const isAktif = namaKelas === kelas;
        const baris = document.createElement('tr');
        if (isAktif) baris.classList.add('baris-aktif');

        baris.innerHTML = `
            <td>
                ${ICON_KELAS[namaKelas] || '♻️'}
                ${namaKelas.charAt(0).toUpperCase() + namaKelas.slice(1)}
                ${isAktif ? ' ✓' : ''}
            </td>
            <td><strong>${prob.toFixed(2)}%</strong></td>
            <td>
                <div class="prob-bar-wrapper">
                    <div class="prob-bar ${isAktif ? 'aktif' : ''}"
                         style="width: ${prob}%"></div>
                </div>
            </td>
        `;
        tabelBody.appendChild(baris);
    });

    // Scroll ke hasil
    hasilCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}


// ============================================================
// CHART.JS - Grafik Probabilitas Horizontal Bar
// ============================================================

function buatChartProbabilitas(probDict, kelasAktif) {
    // Hancurkan chart sebelumnya jika ada
    if (chartInstance) {
        chartInstance.destroy();
    }

    const canvas = document.getElementById('chartProbabilitas');
    const ctx = canvas.getContext('2d');

    // Urutkan berdasarkan probabilitas tertinggi
    const entries = Object.entries(probDict).sort((a, b) => b[1] - a[1]);
    const labels = entries.map(([k]) => k.charAt(0).toUpperCase() + k.slice(1));
    const values = entries.map(([, v]) => v);

    // Warna: hijau untuk prediksi, biru muda untuk lainnya
    const warna = entries.map(([k]) =>
        k === kelasAktif ? 'rgba(76, 175, 80, 0.85)' : 'rgba(33, 150, 243, 0.4)'
    );
    const warnaBorder = entries.map(([k]) =>
        k === kelasAktif ? '#2E7D32' : '#1565C0'
    );

    chartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Probabilitas (%)',
                data: values,
                backgroundColor: warna,
                borderColor: warnaBorder,
                borderWidth: 1.5,
                borderRadius: 6,
            }]
        },
        options: {
            indexAxis: 'y',  // Bar horizontal
            responsive: true,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: (ctx) => ` ${ctx.parsed.x.toFixed(2)}%`
                    }
                }
            },
            scales: {
                x: {
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(0,0,0,0.05)' },
                    ticks: {
                        callback: (val) => val + '%'
                    }
                },
                y: {
                    grid: { display: false }
                }
            }
        }
    });
}


// ============================================================
// HELPER FUNCTIONS
// ============================================================

function tampilkanError(pesan) {
    alertError.textContent = '❌ ' + pesan;
    alertError.style.display = 'block';
}

function sembunyikanError() {
    alertError.style.display = 'none';
    alertError.textContent = '';
}

function formatUkuran(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function resetUI() {
    fileDipilih = null;
    dropZoneIsi.style.display = 'block';
    previewWrapper.style.display = 'none';
    previewGambar.src = '';
    fileInfo.style.display = 'none';
    btnPrediksi.disabled = true;
    hasilCard.style.display = 'none';
    sembunyikanError();
    inputFile.value = '';

    // Hapus highlight kelas
    document.querySelectorAll('.kelas-card').forEach(card => {
        card.classList.remove('aktif');
    });
}
