# Tugas Besar Data Mining: Klasifikasi Musim Hujan dan Kemarau Kota Padang

Repositori Kelompok 1 untuk mata kuliah Data Mining (202613430028), Program Studi
Informatika, Universitas Negeri Padang.

| Nama | NIM | Tahap |
|---|---|---|
| Muhammad Bintang Al Hammaam | 26016699 | P3, persiapan data |
| Bima Satria | 24343052 | P1 dan P2, pemahaman masalah dan data |
| Muhammad Rafi Fatihul Ihsan | 24343016 | P4 dan P5, pemodelan dan evaluasi |

Model yang dipakai adalah Random Forest dengan data meteorologi harian NASA POWER
pada titik 0,95 LS dan 100,35 BT, periode 1 Januari 2020 sampai 7 Desember 2026.

## Isi repositori

| Folder | Isi |
|---|---|
| laporan | Laporan akhir dalam format DOCX dan PDF |
| notebook | Notebook final enam tahap CRISP-DM yang sudah dijalankan |
| data | Dataset harian, 2.533 baris dan 14 atribut |
| kode | Skrip pengambilan data, audit, eksperimen, dan pembuat grafik |
| hasil | Ringkasan JSON, perbandingan model, prediksi backtest, prediksi 2027 |
| grafik | Gambar yang dipakai laporan |

## Hasil utama

| Metrik | Nilai |
|---|---|
| Akurasi data uji 2025-2026 | 0,7918 |
| Macro F1 | 0,7848 |
| ROC-AUC | 0,8559 |
| Recall kelas hujan | 0,8014 dengan selang 0,7618 sampai 0,8389 |
| Presisi kelas hujan | 0,8469 dengan selang 0,8106 sampai 0,8811 |

Data uji berjumlah 706 hari: 428 hari hujan dan 278 hari kemarau. Model menangkap
343 hari hujan dan melewatkan 85 hari. Dari 405 peringatan hujan, 62 di antaranya
jatuh pada hari kemarau.

## Cara menjalankan notebook

1. Pasang Python 3.11 atau lebih baru dengan pustaka pandas, numpy, scikit-learn,
   matplotlib, dan jupyter.
2. Buka folder notebook, lalu jalankan `jupyter notebook`.
3. Buka `Notebook_Final_Enam_Tahap.ipynb` dan pilih Restart and Run All.
4. Notebook membaca dataset dari `../data/dataset_cuaca_padang_2020_2026_revisi1.csv`
   dan menulis `hasil_notebook.json` di folder yang sama.

Waktu jalan sekitar dua sampai empat menit pada laptop biasa.

## Catatan pemakaian

Hasil ini adalah backtest, bukan prakiraan resmi. Model hanya mencakup satu titik
koordinat, label dibentuk dari aturan kelompok, dan periode uji terbatas dua tahun.
Pemakaian untuk keputusan tanam perlu disertai pemeriksaan oleh penyuluh.
