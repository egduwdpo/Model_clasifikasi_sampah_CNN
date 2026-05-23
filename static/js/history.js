/**
 * HISTORY.JS - Grafik interaktif halaman history training
 * Menggunakan Chart.js untuk plot accuracy & loss
 */

// chartData dikirim dari Flask (lihat history.html bagian bawah)
// Format: { epochs, accuracy, val_accuracy, loss, val_loss }

document.addEventListener('DOMContentLoaded', () => {
    if (typeof chartData === 'undefined') return;

    buatGrafikAkurasi();
    buatGrafikLoss();
});


// ============================================================
// GRAFIK AKURASI
// ============================================================

function buatGrafikAkurasi() {
    const canvas = document.getElementById('chartAkurasi');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartData.epochs,
            datasets: [
                {
                    label: 'Training Accuracy',
                    data: chartData.accuracy,
                    borderColor: '#2196F3',
                    backgroundColor: 'rgba(33,150,243,0.1)',
                    borderWidth: 2.5,
                    pointRadius: 2,
                    tension: 0.3,
                    fill: true
                },
                {
                    label: 'Validation Accuracy',
                    data: chartData.val_accuracy,
                    borderColor: '#4CAF50',
                    backgroundColor: 'rgba(76,175,80,0.05)',
                    borderWidth: 2.5,
                    borderDash: [5, 3],
                    pointRadius: 2,
                    tension: 0.3,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: { usePointStyle: true }
                },
                tooltip: {
                    callbacks: {
                        label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(2)}%`
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Epoch' },
                    grid: { color: 'rgba(0,0,0,0.04)' }
                },
                y: {
                    title: { display: true, text: 'Akurasi (%)' },
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(0,0,0,0.04)' },
                    ticks: { callback: (v) => v + '%' }
                }
            }
        }
    });
}


// ============================================================
// GRAFIK LOSS
// ============================================================

function buatGrafikLoss() {
    const canvas = document.getElementById('chartLoss');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartData.epochs,
            datasets: [
                {
                    label: 'Training Loss',
                    data: chartData.loss,
                    borderColor: '#F44336',
                    backgroundColor: 'rgba(244,67,54,0.1)',
                    borderWidth: 2.5,
                    pointRadius: 2,
                    tension: 0.3,
                    fill: true
                },
                {
                    label: 'Validation Loss',
                    data: chartData.val_loss,
                    borderColor: '#FF9800',
                    backgroundColor: 'rgba(255,152,0,0.05)',
                    borderWidth: 2.5,
                    borderDash: [5, 3],
                    pointRadius: 2,
                    tension: 0.3,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: { usePointStyle: true }
                },
                tooltip: {
                    callbacks: {
                        label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(4)}`
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Epoch' },
                    grid: { color: 'rgba(0,0,0,0.04)' }
                },
                y: {
                    title: { display: true, text: 'Loss' },
                    min: 0,
                    grid: { color: 'rgba(0,0,0,0.04)' }
                }
            }
        }
    });
}
