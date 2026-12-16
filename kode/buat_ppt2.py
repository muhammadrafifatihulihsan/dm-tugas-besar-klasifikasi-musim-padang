"""Presentasi tugas besar Data Mining versi rapi: putih, hitam, catatan kaki istilah."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parent.parent
G = BASE / "grafik"
OUT = BASE.parent / "presentasi" / "presentasi" / "Presentasi_TugasBesar_DataMining.pptx"

R = json.load(open(BASE / "hasil/ringkasan.json", encoding="utf-8"))
RF = R["hasil_model"]["Random Forest"]

# ------------------------------------------------------------------ grafik
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 12})

cm = np.array(RF["confusion_matrix"])
fig, ax = plt.subplots(figsize=(4.4, 3.6))
ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.25)
ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=16,
                color="white" if cm[i, j] > cm.max() * 0.6 else "black")
ax.set_xticks([0, 1], ["Kemarau", "Hujan"])
ax.set_yticks([0, 1], ["Kemarau", "Hujan"])
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
fig.savefig(G / "ppt_cm.png", dpi=220)
plt.close(fig)

imp = pd.read_csv(BASE / "hasil/feature_importance.csv").head(8)
label = {"hujan_sum_7h": "Hujan 7 hari (jumlah)", "hujan_mean_7h": "Hujan 7 hari (rata-rata)",
         "hujan_sum_14h": "Hujan 14 hari (jumlah)", "hujan_mean_14h": "Hujan 14 hari (rata-rata)",
         "hari_ke_tahun": "Posisi hari dalam tahun", "hujan_lag1": "Hujan kemarin",
         "hari_cos": "Gelombang tahun (cos)", "hari_sin": "Gelombang tahun (sin)"}
imp["label"] = imp["fitur"].map(lambda x: label.get(x, x))
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.barh(imp["label"][::-1], imp["importance"][::-1], color="#3a3a3a")
ax.set_xlabel("Kontribusi")
ax.grid(axis="x", alpha=0.25, linestyle="--")
ax.grid(axis="y", visible=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(G / "ppt_importance.png", dpi=220)
plt.close(fig)

banding = pd.read_csv(BASE / "hasil/perbandingan_model.csv")
urut = banding[banding["model"].isin(["Baseline mayoritas", "Regresi Logistik", "Random Forest",
                                       "Gradient Boosting"])].copy()
urut = urut.sort_values("macro_f1")
warna = {"Baseline mayoritas": "#c8c8c8", "Regresi Logistik": "#9a9a9a",
         "Random Forest": "#111111", "Gradient Boosting": "#6b6b6b"}
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.barh(urut["model"], urut["macro_f1"], color=[warna[m] for m in urut["model"]])
for y, v in enumerate(urut["macro_f1"]):
    ax.text(v + 0.01, y, f"{v:.3f}".replace(".", ","), va="center", fontsize=11)
ax.set_xlim(0, 0.95)
ax.set_xlabel("Macro F1 pada data uji")
ax.grid(axis="x", alpha=0.25, linestyle="--")
ax.grid(axis="y", visible=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(G / "ppt_banding.png", dpi=220)
plt.close(fig)

d = pd.read_csv(BASE / "hasil/prediksi_backtest_2025_2026.csv").sort_values("prob", ascending=False)
positif = d["musim"].sum()
porsi = np.arange(1, len(d) + 1) / len(d) * 100
tangkap = d["musim"].cumsum().to_numpy() / positif * 100
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.plot(porsi, tangkap, color="#1f1f1f", linewidth=2)
ax.plot([0, 100], [0, 100], linestyle="--", color="#9a9a9a")
ax.set_xlabel("Persentase hari yang diperiksa")
ax.set_ylabel("Hari hujan tertangkap (persen)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 101)
ax.grid(alpha=0.25, linestyle="--")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(G / "ppt_gain.png", dpi=220)
plt.close(fig)

# ------------------------------------------------------------------ pptx
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
KOSONG = prs.slide_layouts[6]
HITAM = RGBColor(0, 0, 0)
ABU = RGBColor(0x55, 0x55, 0x55)
ABU_MUDA = RGBColor(0x99, 0x99, 0x99)
PUTIH = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Times New Roman"
KIRI = 0.95
LEBAR = 11.43


def kotak(slide, x, y, w, h):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    return tf


def tulis(tf, teks, ukuran=20, tebal=False, warna=HITAM, after=8, pertama=True, line=1.18,
          align=PP_ALIGN.LEFT):
    p = tf.paragraphs[0] if pertama else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(after)
    p.line_spacing = line
    r = p.add_run()
    r.text = teks
    r.font.name = FONT
    r.font.size = Pt(ukuran)
    r.font.bold = tebal
    r.font.color.rgb = warna
    return p


def judul_slide(slide, teks):
    tf = kotak(slide, KIRI, 0.5, LEBAR, 0.85)
    tulis(tf, teks, ukuran=30, tebal=True, after=0)


def catatan_kaki(slide, daftar):
    y = 6.28 if len(daftar) <= 2 else 6.05
    tf = kotak(slide, KIRI, y, LEBAR, 0.7)
    for i, teks in enumerate(daftar):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(1)
        p.line_spacing = 1.0
        r = p.add_run()
        r.text = f"{i + 1}  {teks}"
        r.font.name = FONT
        r.font.size = Pt(10.5)
        r.font.color.rgb = ABU


def kaki(slide, nomor=None):
    nomor = len(prs.slides)   # nomor mengikuti urutan slide
    tf = kotak(slide, KIRI, 7.08, 8.0, 0.25)
    tulis(tf, "Data Mining  ·  Kelompok 1", ukuran=9, warna=ABU_MUDA, after=0)
    tf2 = kotak(slide, 12.0, 7.08, 0.38, 0.25)
    tulis(tf2, str(nomor), ukuran=9, warna=ABU_MUDA, after=0, align=PP_ALIGN.RIGHT)


def slide_baru():
    s = prs.slides.add_slide(KOSONG)
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = PUTIH
    return s


def poin(tf, daftar, ukuran=20, jarak=12, pertama=True):
    for i, isi in enumerate(daftar):
        if isinstance(isi, tuple):
            tebal, sisa = isi
            p = tf.paragraphs[0] if (i == 0 and pertama) else tf.add_paragraph()
            p.space_after = Pt(jarak)
            p.line_spacing = 1.18
            r1 = p.add_run(); r1.text = tebal
            r1.font.name = FONT; r1.font.size = Pt(ukuran); r1.font.bold = True; r1.font.color.rgb = HITAM
            r2 = p.add_run(); r2.text = sisa
            r2.font.name = FONT; r2.font.size = Pt(ukuran); r2.font.color.rgb = HITAM
        else:
            p = tf.paragraphs[0] if (i == 0 and pertama) else tf.add_paragraph()
            p.space_after = Pt(jarak)
            p.line_spacing = 1.18
            r = p.add_run()
            r.text = "\u2022  " + isi
            r.font.name = FONT
            r.font.size = Pt(ukuran)
            r.font.color.rgb = HITAM


def angka_besar(slide, deret, y=1.75, ukuran=44):
    n = len(deret)
    lebar = LEBAR / n
    for i, (nilai, label) in enumerate(deret):
        x = KIRI + i * lebar
        tf = kotak(slide, x, y, lebar - 0.25, 1.4)
        tulis(tf, nilai, ukuran=ukuran, tebal=True, after=0)
        tf2 = kotak(slide, x, y + 0.92, lebar - 0.25, 0.6)
        tulis(tf2, label, ukuran=15, warna=ABU, after=0)


def tabel(slide, header, baris, x=KIRI, y=1.75, w=LEBAR, lebar_kolom=None, ukuran=17):
    bentuk = slide.shapes.add_table(len(baris) + 1, len(header), Inches(x), Inches(y),
                                    Inches(w), Inches(0.5 * (len(baris) + 1)))
    t = bentuk.table
    if lebar_kolom:
        for i, ww in enumerate(lebar_kolom):
            t.columns[i].width = Inches(ww)
    for j, isi in enumerate(header):
        sel = t.cell(0, j)
        sel.fill.solid(); sel.fill.fore_color.rgb = PUTIH
        sel.margin_left = sel.margin_right = Inches(0.08)
        tf = sel.text_frame
        tf.text = ""
        tulis(tf, isi, ukuran=ukuran, tebal=True, after=0)
    for i, baris_i in enumerate(baris, start=1):
        for j, isi in enumerate(baris_i):
            sel = t.cell(i, j)
            sel.fill.solid(); sel.fill.fore_color.rgb = PUTIH
            sel.margin_left = sel.margin_right = Inches(0.08)
            tf = sel.text_frame
            tf.text = ""
            tulis(tf, isi, ukuran=ukuran, after=0)
    return t


# ------------------------------------------------------------------ slide 1
s = slide_baru()
tf = kotak(s, KIRI, 1.35, LEBAR, 0.4)
tulis(tf, "PRESENTASI PROYEK DATA MINING", ukuran=13, warna=ABU, after=0)
tf = kotak(s, KIRI, 1.85, LEBAR, 2.5)
tulis(tf, "Klasifikasi periode musim hujan dan kemarau", ukuran=38, tebal=True, after=2, line=1.05)
tulis(tf, "di Kota Padang menggunakan Random Forest", ukuran=38, tebal=True, after=0,
      pertama=False, line=1.05)
tf3 = kotak(s, KIRI, 4.0, LEBAR, 0.5)
tulis(tf3, "Data meteorologi harian NASA POWER 2020-2026", ukuran=19, warna=ABU, after=0)
tf4 = kotak(s, KIRI, 4.95, LEBAR, 1.3)
tulis(tf4, "Muhammad Bintang Al Hammaam  ·  26016699", ukuran=17, after=3)
tulis(tf4, "Bima Satria  ·  24343052", ukuran=17, after=3, pertama=False)
tulis(tf4, "Muhammad Rafi Fatihul Ihsan  ·  24343016", ukuran=17, after=3, pertama=False)
tf5 = kotak(s, KIRI, 6.45, LEBAR, 0.4)
tulis(tf5, "Kelompok 1  ·  Universitas Negeri Padang", ukuran=13, warna=ABU, after=0)

# ------------------------------------------------------------------ slide 2
s = slide_baru()
judul_slide(s, "Masalah")
tf = kotak(s, KIRI, 1.75, LEBAR, 2.8)
poin(tf, [
    "Awal musim hujan bergeser setiap tahun, sulit ditebak dari kalender saja.",
    "Petani perlu tahu kapan musim hujan mulai, bukan hanya total hujan setahun.",
    "Data cuaca harian tersedia, tetapi belum menjadi informasi yang bisa dipakai langsung.",
], ukuran=22, jarak=18)
tf2 = kotak(s, KIRI, 5.0, LEBAR, 0.9)
tulis(tf2, "Bisakah riwayat cuaca harian menebak status musim?", ukuran=26, tebal=True, after=0)
kaki(s, 2)

# ------------------------------------------------------------------ slide 3
s = slide_baru()
judul_slide(s, "Data")
angka_besar(s, [("2.533", "hari pengamatan"), ("14", "atribut¹"), ("6", "tahun, 2020-2026"),
                ("1", "titik koordinat")], y=1.7)
tf = kotak(s, KIRI, 3.95, LEBAR, 2.1)
poin(tf, [
    "Sumber: NASA POWER, titik 0,95 LS dan 100,35 BT.",
    "Label musim dibentuk dari total hujan per dasarian², batas 75 mm, dua dasarian harus sepakat.",
    "Sebaran: 1.588 hari hujan dan 945 hari kemarau, tidak seimbang.",
], ukuran=18, jarak=10)
catatan_kaki(s, [
    "Atribut adalah kolom data, misalnya curah hujan atau suhu.",
    "Dasarian adalah periode sepuluh hari. Satu bulan dibagi menjadi tiga dasarian.",
])
kaki(s, 3)

# ------------------------------------------------------------------ slide 4
s = slide_baru()
judul_slide(s, "Metode: enam tahap CRISP-DM¹")
tf = kotak(s, KIRI, 1.75, 5.4, 4.2)
poin(tf, [
    ("1. Pemahaman masalah  ", "kriteria: macro F1² minimal 0,70, recall³ minimal 0,80"),
    ("2. Pemahaman data  ", "audit mutu, satuan radiasi disamakan"),
    ("3. Persiapan data  ", "25 fitur, cuaca digeser satu hari"),
], ukuran=17, jarak=16)
tf2 = kotak(s, 6.65, 1.75, 5.7, 4.2)
poin(tf2, [
    ("4. Pemodelan  ", "Random Forest, ambang dipilih dari data latih"),
    ("5. Evaluasi  ", "706 hari uji, bootstrap 2.000 resampel"),
    ("6. Pemakaian  ", "tiga tingkat peluang untuk keputusan tanam"),
], ukuran=17, jarak=16)
catatan_kaki(s, [
    "CRISP-DM adalah kerangka kerja standar proyek data mining dengan enam tahap.",
    "Macro F1 menggabungkan presisi dan recall ke dalam satu nilai; makin tinggi makin baik.",
    "Recall adalah bagian kejadian yang berhasil ditemukan model.",
])
kaki(s, 4)

# ------------------------------------------------------------------ slide 5
s = slide_baru()
judul_slide(s, "Mengapa Random Forest")
tf = kotak(s, KIRI, 1.7, LEBAR, 4.1)
poin(tf, [
    ("Data bersatuan campuran dan saling berkorelasi. ",
     "Tidak perlu normalisasi, tahan terhadap atribut yang bertumpuk."),
    ("Hubungan tidak linear. ", "Bisa menangkap ambang dan interaksi, misalnya hujan tujuh hari terakhir."),
    ("Kelas tidak seimbang. ", "Bobot kelas¹ menjaga kelas kemarau tetap terbaca."),
    ("Bisa dijelaskan. ", "Kepentingan atribut mudah dibaca pengguna."),
], ukuran=20, jarak=14)
tf3 = kotak(s, KIRI, 5.75, LEBAR, 0.4)
tulis(tf3, "Gradient Boosting 0,800 sedikit lebih tinggi, tetapi selisih belum signifikan dan Random Forest lebih stabil di dua lipatan awal.",
      ukuran=14, warna=ABU, after=0)
catatan_kaki(s, [
    "Bobot kelas membuat kesalahan pada kelas yang lebih sedikit dihukum lebih berat. Baseline adalah tebakan sederhana, misalnya selalu menebak hujan.",
])
kaki(s, 5)

# ------------------------------------------------------------------ slide 6
s = slide_baru()
judul_slide(s, "Hasil pada data uji")
angka_besar(s, [("79,18 %", "akurasi"), ("0,7848", "macro F1"), ("0,8559", "ROC-AUC¹"),
                ("80,14 %", "recall² kelas hujan")], y=1.7)
tf = kotak(s, KIRI, 3.95, LEBAR, 2.0)
poin(tf, [
    "706 hari uji, periode 2025-2026: 428 hari hujan dan 278 hari kemarau.",
    "Selang kepercayaan 95 persen (bootstrap³): recall 0,762 sampai 0,839, presisi 0,811 sampai 0,881.",
    "Kedua kriteria keberhasilan terpenuhi.",
], ukuran=18, jarak=10)
catatan_kaki(s, [
    "ROC-AUC mengukur kemampuan model memisahkan dua kelas; 1 berarti sempurna.",
    "Recall adalah bagian hari hujan yang berhasil ditemukan model.",
    "Bootstrap mengulang pengambilan sampel acak 2.000 kali untuk melihat batas wajar hasil.",
])
kaki(s, 6)

# ------------------------------------------------------------------ slide 7
s = slide_baru()
judul_slide(s, "Di mana model benar dan salah")
s.shapes.add_picture(str(G / "ppt_cm.png"), Inches(KIRI), Inches(1.65), height=Inches(4.3))
tf = kotak(s, 6.9, 1.85, 5.4, 3.9)
poin(tf, [
    ("343 dari 428 ", "hari hujan tertangkap."),
    ("85 hari hujan ", "terlewat."),
    ("62 dari 405 ", "peringatan hujan ternyata hari kemarau."),
], ukuran=20, jarak=18)
catatan_kaki(s, [
    "Confusion matrix: tabel jumlah tebakan benar dan salah. Baris adalah keadaan sebenarnya, kolom adalah tebakan model.",
])
kaki(s, 7)

# ------------------------------------------------------------------ slide 8
s = slide_baru()
judul_slide(s, "Dibanding model lain")
s.shapes.add_picture(str(G / "ppt_banding.png"), Inches(KIRI), Inches(1.75), height=Inches(3.9))
tf = kotak(s, 8.5, 1.9, 3.9, 3.6)
poin(tf, [
    "Baseline hanya 0,377.",
    "Random Forest 0,785, regresi logistik 0,725.",
    "Gradient Boosting¹ 0,800, unggul tipis tetapi belum meyakinkan.",
], ukuran=16, jarak=14)
catatan_kaki(s, [
    "Gradient Boosting adalah kumpulan pohon yang saling memperbaiki kesalahan pohon sebelumnya.",
])
kaki(s, 8)

# ------------------------------------------------------------------ slide 9 baru
s = slide_baru()
judul_slide(s, "Bukti pemilihan model")
tabel(s, ["Periode uji", "Macro F1 RF", "Macro F1 GB", "Akurasi RF", "Akurasi GB"], [
    ["2023", "0,574", "0,544", "61,6", "58,1"],
    ["2024", "0,721", "0,651", "79,5", "74,0"],
    ["2025-2026", "0,787", "0,805", "79,5", "81,6"],
], lebar_kolom=[2.6, 2.3, 2.3, 2.1, 2.1], ukuran=16, y=1.65)
tf = kotak(s, KIRI, 3.95, LEBAR, 2.1)
poin(tf, [
    "Selisih macro F1 pada data uji utama 0,018, dengan selang kepercayaan 95 persen -0,013 sampai 0,048.",
    "Uji McNemar memberi nilai p 0,195, jadi belum ada bukti satu model lebih unggul.",
    "Random Forest unggul di dua lipatan yang data latihnya lebih sedikit.",
], ukuran=17, jarak=12)
catatan_kaki(s, [
    "Bootstrap berpasangan mengulang 2.000 sampel hari uji untuk mengukur batas wajar selisih dua model.",
    "Uji McNemar membandingkan pasangan benar dan salah pada hari yang sama.",
    "RF adalah Random Forest, GB adalah Gradient Boosting.",
])
kaki(s)

# ------------------------------------------------------------------ slide 10
s = slide_baru()
judul_slide(s, "Atribut paling berpengaruh")
s.shapes.add_picture(str(G / "ppt_importance.png"), Inches(KIRI), Inches(1.75), height=Inches(4.1))
tf = kotak(s, 8.2, 1.95, 4.2, 3.5)
poin(tf, [
    "Hujan tujuh hari terakhir paling menentukan¹.",
    "Disusul jendela 14 hari dan posisi hari dalam tahun.",
    "Suhu dan angin memberi kontribusi kecil.",
], ukuran=17, jarak=14)
catatan_kaki(s, [
    "Kepentingan atribut menunjukkan seberapa besar satu kolom membantu model membedakan musim.",
])
kaki(s, 9)

# ------------------------------------------------------------------ slide 10
s = slide_baru()
judul_slide(s, "Peringatan dini dengan sumber daya terbatas")
s.shapes.add_picture(str(G / "ppt_gain.png"), Inches(KIRI), Inches(1.75), height=Inches(4.1))
tf = kotak(s, 8.2, 1.95, 4.2, 3.5)
poin(tf, [
    "Memeriksa 100 hari berpeluang tertinggi menangkap 88 dari 428 hari hujan.",
    "Presisi¹ 50 hari teratas 94 persen.",
    "Makin banyak diperiksa, presisi turun tetapi tetap di atas proporsi dasar.",
], ukuran=16, jarak=12)
catatan_kaki(s, [
    "Presisi adalah dari hari yang ditandai hujan, berapa yang benar-benar hujan. Kurva gain memperlihatkan hasilnya bila pemeriksaan dilakukan bertahap.",
])
kaki(s, 10)

# ------------------------------------------------------------------ slide 11
s = slide_baru()
judul_slide(s, "Rekomendasi tindakan")
tabel(s, ["Peluang hujan¹", "Tindakan", "Penanggung jawab"], [
    ["0,70 ke atas", "Siapkan lahan dan persemaian", "Kelompok tani"],
    ["0,47 sampai 0,70", "Pantau harian, siapkan bibit", "Penyuluh"],
    ["Di bawah 0,47", "Perlakukan sebagai kemarau, fokus irigasi", "Kelompok tani"],
], lebar_kolom=[3.0, 6.3, 2.1], ukuran=17)
tf = kotak(s, KIRI, 4.7, LEBAR, 1.0)
poin(tf, ["Contoh 7 Desember 2026: peluang hujan 88,2 persen, hujan tujuh hari terakhir 141 mm."],
     ukuran=17, jarak=8)
catatan_kaki(s, [
    "Peluang hujan adalah angka 0 sampai 1 dari model; makin besar, makin yakin hari itu hujan. Ambang 0,47 dipilih dari data latih.",
])
kaki(s, 11)

# ------------------------------------------------------------------ slide 12
s = slide_baru()
judul_slide(s, "Batasan")
tf = kotak(s, KIRI, 1.75, LEBAR, 4.0)
poin(tf, [
    "Ini backtest¹, bukan prakiraan resmi BMKG.",
    "Satu titik koordinat, periode uji dua tahun.",
    "Label dibentuk dari aturan kelompok sendiri.",
    "Model memakai data sampai satu hari sebelumnya (H-1²).",
    "Perkiraan 2027 hanya skenario tahun normal.",
], ukuran=20, jarak=14)
catatan_kaki(s, [
    "Backtest adalah menguji model pada data masa lalu yang tidak dipakai saat pelatihan.",
    "H-1 berarti data sampai satu hari sebelum hari yang diprediksi.",
])
kaki(s, 12)

# ------------------------------------------------------------------ slide 13
s = slide_baru()
judul_slide(s, "Kesimpulan")
tf = kotak(s, KIRI, 1.75, LEBAR, 4.2)
poin(tf, [
    "Random Forest memisahkan musim dengan macro F1 0,785 pada 706 hari uji.",
    "Atribut utama: hujan sepekan terakhir, bukan suhu atau angin.",
    "Model layak untuk peringatan dini dan kalender tanam dengan tiga tingkat peluang.",
], ukuran=21, jarak=20)
kaki(s, 13)

# ------------------------------------------------------------------ slide 14
s = slide_baru()
judul_slide(s, "Pembagian kerja")
tabel(s, ["Anggota", "Tahap", "Peran"], [
    ["Muhammad Bintang Al Hammaam", "P3 dan P4", "Persiapan data, rekayasa fitur, pemodelan"],
    ["Bima Satria", "P1 dan P2", "Pemahaman masalah, pengumpulan, audit data"],
    ["Muhammad Rafi Fatihul Ihsan", "P4 dan P5", "Pemodelan, evaluasi, dan laporan"],
], lebar_kolom=[4.2, 1.9, 5.3], ukuran=16)
tf = kotak(s, KIRI, 4.9, LEBAR, 0.8)
tulis(tf, "Terima kasih", ukuran=30, tebal=True, after=0)
kaki(s, 14)

prs.save(OUT)
print("tersimpan:", OUT, "| slide:", len(prs.slides))
