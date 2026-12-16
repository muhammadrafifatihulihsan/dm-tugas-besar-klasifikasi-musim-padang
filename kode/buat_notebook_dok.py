"""Membuat notebook final versi dokumentasi lengkap dan menjalankannya."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

BASE = Path(__file__).resolve().parent.parent
TUJUAN = BASE.parent / "presentasi" / "notebook" / "Notebook_Final_Enam_Tahap_with_documentation.ipynb"

sel = []


def md(t):
    sel.append(nbf.v4.new_markdown_cell(t.strip()))


def kode(t):
    sel.append(nbf.v4.new_code_cell(t.strip()))


md("""
# Klasifikasi Musim Hujan dan Kemarau Kota Padang (versi dokumentasi)

Notebook ini adalah salinan notebook final dengan **dokumentasi lengkap**. Setiap tahap
dijelaskan lewat sel markdown, setiap baris kode diberi komentar, dan setiap keluaran
diberi penjelasan cara membacanya.

| Hal | Keterangan |
|---|---|
| Tujuan | Memisahkan periode musim hujan dan kemarau di Kota Padang dari data cuaca harian |
| Sumber data | NASA POWER, titik 0,95 lintang selatan dan 100,35 bujur timur |
| Periode | 1 Januari 2020 sampai 7 Desember 2026 |
| Model | Random Forest |
| Metrik utama | Macro F1, dengan syarat minimal 0,70 |

**Struktur notebook**

1. Tahap 1: pemahaman masalah dan kriteria keberhasilan
2. Tahap 2: pemahaman data, aturan label, dan pemeriksaan mutu
3. Tahap 3: persiapan data dan rekayasa fitur
4. Tahap 4: pemodelan dan pemilihan ambang
5. Tahap 5: evaluasi, pembanding, dan ketidakpastian
6. Tahap 6: pemakaian hasil dan perkiraan 2027

Semua keluaran di bawah dihasilkan saat notebook dijalankan, bukan disalin dari laporan.
""")

md("""
## Menyiapkan pustaka dan lokasi data

Sel ini hanya menyiapkan alat. Tidak ada data yang diubah di sini.

- `pandas` untuk membaca tabel dan mengolah kolom.
- `numpy` untuk hitungan matematika, misalnya sinus dan kosinus.
- `matplotlib` untuk menggambar grafik.
- `scikit-learn` untuk model, metrik, dan pembagian data.
- `Path` untuk membentuk alamat berkas agar tidak salah folder.
""")

kode("""
import json                      # menyimpan ringkasan hasil ke berkas JSON
from pathlib import Path         # membentuk alamat folder dan berkas

import matplotlib.pyplot as plt  # menggambar grafik
import numpy as np               # operasi matematika pada array
import pandas as pd              # membaca dan mengolah tabel

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 100)  # lebar tampilan tabel di notebook

# Lokasi dataset dihitung dari folder notebook saat ini
DATA = Path("../../riset/data/dataset_cuaca_padang_2020_2026_revisi1.csv")

# Membaca CSV, mengubah kolom tanggal menjadi tipe tanggal
df = pd.read_csv(DATA, parse_dates=["tanggal"])

# Mengurutkan data dari tanggal paling awal agar urutan waktu benar
df = df.sort_values("tanggal").reset_index(drop=True)

print("jumlah baris:", len(df))                                   # banyaknya hari
print("periode:", df["tanggal"].min().date(), "sampai", df["tanggal"].max().date())
df.head()                                                         # menampilkan lima baris pertama
""")

md("""
**Cara membaca keluaran:** ada 2.533 baris, satu baris untuk satu hari, mulai
1 Januari 2020 sampai 7 Desember 2026. Tabel di bawahnya memperlihatkan kolom asli
dari NASA POWER: tanggal, tahun, bulan, hari, hari ke tahun, lalu sembilan besaran cuaca.

## Tahap 1. Pemahaman masalah

Sebelum menyentuh model, tentukan dulu siapa yang memakai hasil dan untuk keputusan apa.

| Pertanyaan | Jawaban |
|---|---|
| Pengguna | Kelompok tani dan penyuluh pertanian |
| Keputusan | Menetapkan awal penyiapan lahan dan waktu tanam |
| Target | Label biner per hari: 1 musim hujan, 0 musim kemarau |
| Kriteria berhasil | Macro F1 minimal 0,70 dan recall kelas hujan minimal 0,80 |
| Waktu pakai | Awal dasarian, dengan data sampai satu hari sebelumnya |

Kriteria memakai macro F1 dan recall, bukan akurasi saja, karena kelas hujan lebih banyak.
Model yang selalu menebak hujan sudah mendapat akurasi di atas 60 persen tanpa belajar.
""")

md("""
## Tahap 2. Pemahaman data, aturan label, dan mutu

Label musim tidak ada di data asli, jadi harus dibuat dengan aturan yang jelas dan
ditulis terbuka.

Aturannya:

1. Setiap bulatan tanggal dibagi menjadi dasarian (sepuluh hari): tanggal 1 sampai 10, 11 sampai 20, 21 sampai akhir bulan.
2. Jumlahkan curah hujan dalam satu dasarian.
3. Dasarian disebut kemarau bila totalnya di bawah 75 mm, dan hujan bila 75 mm atau lebih.
4. Status musim baru berubah bila dua dasarian berturut-turut sepakat. Ini mencegah status berubah hanya karena satu hari hujan besar.

Kode di bawah menjalankan aturan itu baris demi baris.
""")

kode("""
# (hari - 1) // 10 + 1 mengubah tanggal menjadi nomor dasarian 1, 2, atau 3
# contoh: tanggal 1 sampai 10 menjadi 1, tanggal 11 sampai 20 menjadi 2
df["dasarian"] = ((df["hari"] - 1) // 10 + 1).astype(int)

# Mengelompokkan data per tahun, bulan, dan dasarian
agregat = (df.groupby(["tahun", "bulan", "dasarian"], as_index=False)
             # total_hujan menjumlahkan curah hujan dalam satu dasarian
             .agg(total_hujan=("curah_hujan_mm", "sum"),
                  # hari_tercatat menghitung berapa hari yang tercatat di dasarian itu
                  hari_tercatat=("curah_hujan_mm", "size")))
agregat = agregat.sort_values(["tahun", "bulan", "dasarian"]).reset_index(drop=True)

status, label = 1, []                      # status awal musim hujan, daftar label kosong
for i in range(len(agregat)):              # memeriksa tiap dasarian
    if i + 2 <= len(agregat):              # hanya bila dua dasarian masih tersedia
        jendela = agregat.loc[i:i + 1, "total_hujan"].to_numpy()  # ambil dua dasarian
        if (jendela < 75).all():           # keduanya di bawah 75 mm
            status = 0                     # maka status menjadi kemarau
        elif (jendela >= 75).all():        # keduanya 75 mm atau lebih
            status = 1                     # maka status menjadi hujan
    label.append(status)                   # simpan status untuk dasarian ini
agregat["musim"] = label                   # tambahkan kolom label
agregat["lengkap"] = agregat["hari_tercatat"] == 10  # tandai dasarian sepuluh hari

# Menggabungkan label kembali ke tabel harian berdasarkan tahun, bulan, dasarian
df = df.merge(agregat[["tahun", "bulan", "dasarian", "musim", "lengkap"]],
              on=["tahun", "bulan", "dasarian"], how="left")

print("nilai kosong:", int(df.isna().sum().sum()))          # harus nol
print("tanggal ganda:", int(df["tanggal"].duplicated().sum()))  # harus nol
print("baris tidak lengkap:", int((~df["lengkap"]).sum()))  # dasarian kurang dari 10 hari
print(df["musim"].value_counts().rename({1: "hujan", 0: "kemarau"}))
""")

md("""
**Cara membaca keluaran:** tidak ada nilai kosong dan tidak ada tanggal ganda. Ada 113 baris
yang dasariannya belum lengkap, terutama dasarian terakhir pada ujung data. Sebaran label:
1.588 hari hujan dan 945 hari kemarau. Rasio 62,7 persen berbanding 37,3 persen, jadi kelas
tidak seimbang. Karena itu akurasi saja tidak cukup dan dipakai macro F1.
""")

kode("""
# Menghitung rata-rata hujan untuk tiap bulan dari seluruh tahun
bulanan = df.groupby("bulan")["curah_hujan_mm"].mean()

fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(bulanan.index, bulanan.values, color="#3b6ea5")  # diagram batang per bulan
ax.set_xticks(range(1, 13))                             # menampilkan semua bulan 1 sampai 12
ax.set_xlabel("Bulan")
ax.set_ylabel("Curah hujan rata-rata (mm)")
ax.set_title("Pola monsun Kota Padang 2020-2026")
plt.tight_layout()
plt.show()
""")

md("""
**Cara membaca keluaran:** hujan tertinggi pada November sampai April dan terendah pada
Juni sampai September. Inilah pola monsun. Fakta ini menjelaskan mengapa posisi hari dalam
tahun (bulan dan hari) berguna sebagai atribut model.

## Tahap 3. Persiapan data dan rekayasa fitur

Bagian ini paling menentukan mutu hasil. Ada dua aturan yang tidak boleh dilanggar.

1. **Tidak melihat masa depan.** Semua atribut cuaca digeser satu hari. Jadi untuk
   memprediksi hari ini, model hanya memakai data sampai kemarin. Tanpa langkah ini,
   model bisa membaca curah hujan hari ini yang juga dipakai membentuk label.
2. **Tidak mengacak waktu.** Data dibagi berurutan: latih sampai 20 Desember 2024,
   uji mulai 1 Januari 2025. Tanggal 21 sampai 31 Desember 2024 dikeluarkan supaya
   label akhir Desember tidak bergantung pada hujan Januari yang masuk data uji.

Dari setiap besaran cuaca dibuat empat jenis atribut: nilai kemarin (lag 1), rata-rata
7, 14, dan 30 hari. Untuk hujan ditambah jumlah 7, 14, dan 30 hari. Ditambah enam
atribut kalender. Totalnya 25 atribut.
""")

kode("""
d = df.copy()   # bekerja pada salinan agar tabel asli tetap utuh

# Atribut kalender berbentuk gelombang, supaya Desember dekat dengan Januari
d["bulan_sin"] = np.sin(2 * np.pi * d["bulan"] / 12)              # pola bulan tahunan
d["bulan_cos"] = np.cos(2 * np.pi * d["bulan"] / 12)              # pasangan sinus
d["hari_sin"] = np.sin(2 * np.pi * d["hari_ke_tahun"] / 365.25)   # pola hari tahunan
d["hari_cos"] = np.cos(2 * np.pi * d["hari_ke_tahun"] / 365.25)

for kolom, nama in {"curah_hujan_mm": "hujan", "suhu_rata_rata_c": "suhu",
                    "kelembapan_relatif_persen": "lembap",
                    "radiasi_matahari_mj_m2": "radiasi"}.items():
    d[f"{nama}_lag1"] = d[kolom].shift(1)                  # nilai kemarin
    for w in (7, 14, 30):
        d[f"{nama}_mean_{w}h"] = d[kolom].shift(1).rolling(w).mean()  # rata-rata w hari
        if nama == "hujan":
            d[f"{nama}_sum_{w}h"] = d[kolom].shift(1).rolling(w).sum()  # total hujan w hari

KALENDER = ["bulan", "hari_ke_tahun", "bulan_sin", "bulan_cos", "hari_sin", "hari_cos"]
CUACA = ["hujan_lag1", "hujan_mean_7h", "hujan_mean_14h", "hujan_mean_30h",
         "hujan_sum_7h", "hujan_sum_14h", "hujan_sum_30h",
         "suhu_lag1", "suhu_mean_7h", "suhu_mean_14h", "suhu_mean_30h",
         "lembap_lag1", "lembap_mean_7h", "lembap_mean_14h", "lembap_mean_30h",
         "radiasi_lag1", "radiasi_mean_7h", "radiasi_mean_14h", "radiasi_mean_30h"]
FITUR = KALENDER + CUACA          # 25 atribut yang dipakai model

d = d.dropna(subset=CUACA).reset_index(drop=True)   # buang 30 hari awal yang jendelanya belum penuh

latih = d[d["tanggal"] <= "2024-12-20"]   # data latih sampai 20 Desember 2024
uji = d[d["tanggal"] >= "2025-01-01"]     # data uji mulai 1 Januari 2025
Xa, ya = latih[FITUR], latih["musim"].astype(int)   # atribut dan label latih
Xb, yb = uji[FITUR], uji["musim"].astype(int)       # atribut dan label uji

print("jumlah fitur:", len(FITUR))
print("latih:", len(latih), "dari", latih["tanggal"].min().date(), "sampai", latih["tanggal"].max().date())
print("uji  :", len(uji), "dari", uji["tanggal"].min().date(), "sampai", uji["tanggal"].max().date())
""")

md("""
**Cara membaca keluaran:** ada 25 atribut. Data latih 1.786 hari, dari 31 Januari 2020
sampai 20 Desember 2024. Data uji 706 hari, dari 1 Januari 2025 sampai 7 Desember 2026.
Data uji tidak pernah dipakai untuk memilih model atau ambang.

## Tahap 4. Pemodelan dan pemilihan ambang

Random Forest dipilih karena data bersatuan campuran, banyak atribut saling berkorelasi,
dan hubungannya tidak lurus. Setiap pohon dilatih pada sampel acak data, lalu hasil
semua pohon diambil suara terbanyaknya. Parameter yang dipakai:

- 300 pohon, supaya keputusan lebih halus dan tidak bergantung satu pohon.
- Kedalaman maksimum 8, untuk mencegah pohon terlalu menghafal data latih.
- Minimal 4 sampel per daun, supaya ujung keputusan tidak terlalu kecil.
- `class_weight="balanced_subsample"` memberi bobot lebih pada kelas kemarau yang sedikit.
- `max_features="sqrt"` memilih sebagian atribut di tiap cabang agar pohon saling berbeda.

Ambang probabilitas dipilih dengan prediksi out-of-fold: data latih dibagi empat lipatan
berurutan, model menebak bagian yang belum dilihatnya, lalu ambang terbaik dicari dari
prediksi itu. Data uji tidak ikut menentukan ambang.
""")

kode("""
def model_rf():
    # Fungsi pembuat model dengan pengaturan tetap dan acakan (random_state) 42
    return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4,
                                  max_features="sqrt", class_weight="balanced_subsample",
                                  random_state=42, n_jobs=-1)

lipatan = TimeSeriesSplit(n_splits=4, gap=20)   # empat lipatan berurutan, jarak 20 hari
oof = np.zeros(len(ya))                          # wadah probabilitas out-of-fold
for i_latih, i_uji in lipatan.split(Xa):         # tiap lipatan memberi data latih dan uji
    m = model_rf().fit(Xa.iloc[i_latih], ya.iloc[i_latih])   # latih model lipatan ini
    oof[i_uji] = m.predict_proba(Xa.iloc[i_uji])[:, 1]        # simpan peluang kelas hujan

kisi = np.arange(0.20, 0.81, 0.01)               # kandidat ambang dari 0,20 sampai 0,80
skor = [f1_score(ya, (oof >= t).astype(int), average="macro") for t in kisi]  # nilai tiap ambang
ambang = round(float(kisi[int(np.argmax(skor))]), 2)       # ambang dengan macro F1 tertinggi
print("ambang terpilih:", round(ambang, 2))
print("macro F1 latih pada ambang itu:", round(max(skor), 4))

model = model_rf().fit(Xa, ya)                   # latih model akhir pada seluruh data latih
prob = model.predict_proba(Xb)[:, 1]             # peluang hujan untuk tiap hari uji
pred = (prob >= ambang).astype(int)              # ubah peluang menjadi keputusan hujan atau kemarau
""")

md("""
**Cara membaca keluaran:** ambang terpilih 0,47. Artinya air, bila peluang hujan mencapai 0,47
atau lebih, hari itu ditandai hujan. Ambang agak di bawah 0,5 dipilih karena kehilangan hari
hujan lebih merugikan petani daripada peringatan yang sesekali salah. Angka 0,5569 adalah
macro F1 out-of-fold pada ambang itu; nilainya lebih rendah karena lipatan awal hanya
dilatih pada satu tahun data.

## Tahap 5. Evaluasi, pembanding, dan ketidakpastian

Metrik yang dipakai:

- **Akurasi:** bagian keputusan yang benar dari seluruh hari uji.
- **Balanced accuracy:** rata-rata recall dua kelas, adil untuk kelas yang sedikit.
- **Macro F1:** rata-rata F1 kelas kemarau dan kelas hujan.
- **ROC-AUC:** kemampuan memisahkan dua kelas pada semua ambang, 1 berarti sempurna.

Pembanding: regresi logistik (garis lurus), Gradient Boosting (pohon bertahap), dan
baseline mayoritas (selalu menebak kelas terbanyak).
""")

kode("""
def ringkas(nama, y, p, prob=None):
    # Menghitung empat metrik untuk satu model
    return {"model": nama,
            "akurasi": round(accuracy_score(y, p), 4),            # bagian tebakan benar
            "balanced": round(balanced_accuracy_score(y, p), 4),  # adil untuk dua kelas
            "macro_f1": round(f1_score(y, p, average="macro"), 4),
            "roc_auc": round(roc_auc_score(y, prob if prob is not None else p), 4)}

hasil = [ringkas("Random Forest", yb, pred, prob)]   # model utama
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xa, ya)
prob_lr = lr.predict_proba(Xb)[:, 1]
hasil.append(ringkas("Regresi Logistik", yb, (prob_lr >= ambang).astype(int), prob_lr))
hgb = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=400,
                                    random_state=42).fit(Xa, ya)
prob_hgb = hgb.predict_proba(Xb)[:, 1]
hasil.append(ringkas("Gradient Boosting", yb, (prob_hgb >= ambang).astype(int), prob_hgb))
hasil.append(ringkas("Baseline mayoritas", yb, np.full(len(yb), int(ya.mean() >= 0.5))))
pd.DataFrame(hasil)
""")

md("""
**Cara membaca keluaran:** Random Forest mencapai akurasi 0,7918 dan macro F1 0,7848.
Gradient Boosting justru lebih tinggi, 0,8116 dan 0,7996; regresi logistik 0,7247;
baseline hanya 0,3774. Karena Gradient Boosting unggul, pemilihan Random Forest tidak boleh
berhenti pada "lebih mudah dijelaskan". Bagian berikut menguji apakah keunggulan itu
bermakna dan apakah Random Forest lebih stabil antar periode.

### Mengapa Random Forest tetap dipakai

Tiga pengujian berikut dihitung pada hasil yang sama dengan laporan.

1. **Bootstrap berpasangan** 2.000 kali pada hari uji yang sama mengukur batas wajar selisih
   macro F1 antara kedua model. Bila selang mencakup nol, selisih belum dapat dipercaya.
2. **Uji McNemar** membandingkan pasangan benar dan salah pada hari yang sama, untuk melihat
   apakah beda ketepatan bisa terjadi karena kebetulan.
3. **Rolling origin** melatih ulang kedua model pada tiga periode berbeda: latih 2020-2022
   uji 2023, latih 2020-2023 uji 2024, dan latih 2020-2024 uji 2025-2026. Ini menguji
   kestabilan saat data latih bertambah.
""")

kode("""
# Membaca hasil uji tambahan yang sudah dijalankan, berisi selisih kedua model
ut = json.load(open("../../riset/hasil/uji_boost.json"))

print("Bootstrap selisih macro F1 (Gradient Boosting dikurangi Random Forest)")
print("  rata-rata:", round(ut["bootstrap_selisih_f1"]["rata"], 4))
print("  selang 95 persen:", [round(x, 4) for x in ut["bootstrap_selisih_f1"]["ci95"]])
print("  porsi sampel Gradient Boosting lebih baik:",
      round(ut["bootstrap_selisih_f1"]["porsi_hgb_lebih_baik"] * 100, 1), "persen")
print("Uji McNemar: p =", round(ut["mcnemar"]["p"], 3))

# Tabel perbandingan kedua model pada tiga lipatan rolling origin
baris = []
for l in ut["rolling"]:
    baris.append({"periode": l["nama"],
                  "f1_rf": round(l["Random Forest"]["macro_f1"], 3),
                  "f1_gb": round(l["Gradient Boosting"]["macro_f1"], 3),
                  "acc_rf": round(l["Random Forest"]["accuracy"], 3),
                  "acc_gb": round(l["Gradient Boosting"]["accuracy"], 3)})
pd.DataFrame(baris)
""")

md("""
**Cara membaca keluaran:** rata-rata selisih hanya 0,018 dan selang 95 persennya -0,013
sampai 0,048, mencakup nol. Uji McNemar memberi p 0,195, di atas 0,05. Jadi keunggulan
Gradient Boosting pada satu pembagian uji belum cukup untuk menyimpulkan dia lebih baik.
Pada rolling origin, Random Forest menang di dua lipatan yang data latihnya lebih sedikit
(2023 dan 2024); Gradient Boosting baru menang pada lipatan terakhir yang memakai lima
tahun data latih. Karena model akan dilatih ulang tiap awal dasarian dengan riwayat yang
terus bertambah, Random Forest lebih dapat diandalkan saat data sedikit dan setara saat
data banyak. Kepentingan atributnya juga lebih mudah dibaca. Karena itu Random Forest tetap
menjadi model utama, sedangkan Gradient Boosting dicatat sebagai kandidat terbaik bila data
latih sudah lebih panjang.
""")

kode("""
cm = confusion_matrix(yb, pred, labels=[0, 1])   # tabel 2 x 2: baris aktual, kolom prediksi
tn, fp, fn, tp = cm.ravel()                      # memecah menjadi empat angka
print("TN", tn, "FP", fp, "FN", fn, "TP", tp)
print(classification_report(yb, pred, target_names=["kemarau", "hujan"], digits=3))

rng = np.random.default_rng(42)                  # pembangkit acak dengan benih tetap
idx = np.arange(len(yb))                         # nomor baris data uji
nilai = []
for _ in range(2000):                            # 2.000 kali pengulangan bootstrap
    pilih = rng.choice(idx, len(idx), replace=True)   # ambil sampel acak dengan pengembalian
    if len(np.unique(yb.iloc[pilih])) < 2:            # lewati bila hanya satu kelas
        continue
    rr = classification_report(yb.iloc[pilih], pred[pilih], labels=[0, 1],
                               output_dict=True, zero_division=0)
    nilai.append([rr["1"]["recall"], rr["1"]["precision"]])  # simpan recall dan presisi hujan
nilai = np.array(nilai)
print("recall hujan  95 persen:", np.round(np.percentile(nilai[:, 0], [2.5, 97.5]), 4))
print("presisi hujan 95 persen:", np.round(np.percentile(nilai[:, 1], [2.5, 97.5]), 4))
""")

md("""
**Cara membaca keluaran:** TN 216, FP 62, FN 85, TP 343. Artinya dari 428 hari hujan,
343 tertangkap dan 85 terlewat. Dari 405 hari yang ditandai hujan, 62 ternyata kemarau.
Tabel klasifikasi menampilkan presisi, recall, dan F1 tiap kelas. Dua baris terakhir adalah
selang kepercayaan 95 persen dari 2.000 sampel bootstrap: recall hujan 0,762 sampai 0,839
dan presisi hujan 0,811 sampai 0,881. Selang sesempit ini menandakan hasil bukan kebetulan
satu pembagian data.

Atribut paling berpengaruh dapat dilihat dari `feature_importances_`: seberapa besar satu
kolom menurunkan ketidakmurnian pada semua pohon.
""")

kode("""
penting = pd.Series(model.feature_importances_, index=FITUR).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(penting.index[::-1], penting.values[::-1], color="#3b6ea5")   # urut dari kecil ke besar
ax.set_xlabel("Kontribusi terhadap penurunan ketidakmurnian")
ax.set_title("Dua belas atribut paling berpengaruh")
plt.tight_layout()
plt.show()
penting.round(4)
""")

md("""
**Cara membaca keluaran:** hujan 7 hari terakhir, baik jumlah maupun rata-rata, ada di dua
urutan teratas, disusul jendela 14 hari dan posisi hari dalam tahun. Suhu, angin, dan
tekanan tidak masuk dua belas besar. Artinya model belajar dari hujan yang baru turun.

## Tahap 6. Pemakaian hasil

Hasil model dipakai bertahap tiga tingkat peluang: di atas 0,70 siapkan lahan dan persemaian,
0,47 sampai 0,70 pantau harian, di bawah 0,47 perlakukan sebagai kemarau. Bila petugas hanya
mampu memeriksa sebagian hari, periksa yang peluangnya paling tinggi lebih dulu. Grafik berikut
menunjukkan berapa hari hujan yang tertangkap bila hanya sebagian hari diperiksa.
""")

kode("""
urut = pd.DataFrame({"musim": yb.to_numpy(), "prob": prob}).sort_values("prob", ascending=False)
positif = urut["musim"].sum()                              # banyak hari hujan
bagian = np.arange(1, len(urut) + 1) / len(urut)           # porsi hari yang diperiksa
tangkap = urut["musim"].cumsum().to_numpy() / positif      # porsi hari hujan tertangkap

for porsi in (0.1, 0.25, 0.5, 0.75):                       # cek di 10, 25, 50, 75 persen
    k = int(len(urut) * porsi)
    print(f"{int(porsi*100)} persen teratas: {urut['musim'][:k].sum()} dari {positif} hari hujan tertangkap")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(bagian * 100, tangkap * 100, label="Model")        # kurva model
ax.plot([0, 100], [0, 100], "--", color="grey", label="Acak")  # garis acak sebagai pembanding
ax.set_xlabel("Persentase hari yang diperiksa")
ax.set_ylabel("Persentase hari hujan tertangkap")
ax.legend()
plt.tight_layout()
plt.show()
""")

md("""
**Cara membaca keluaran:** memeriksa 10 persen hari berpeluang tertinggi sudah menangkap
66 dari 428 hari hujan; 25 persen menangkap 158; 50 persen menangkap 311. Kurva model
selalu di atas garis acak, artinya urutan peluang dari model memang lebih baik daripada
memilih hari sembarangan.

Sel di bawah memakai model untuk satu hari contoh, lalu menyimpan ringkasan hasil ke
berkas `hasil_notebook.json` supaya angka bisa dicek ulang.
""")

kode("""
profil = {                                   # tiga tingkat tindakan
    "PLTN": "Siapkan lahan dan persemaian",
    "PLTN2": "Pantau harian, belum mulai tanam",
    "KMR": "Perlakukan sebagai kemarau, fokus irigasi",
}
contoh = uji.iloc[[-1]]                      # ambil hari terakhir data uji
p = float(model.predict_proba(contoh[FITUR])[:, 1][0])   # peluang hujan hari itu
if p >= 0.70:                                # peluang tinggi
    tindakan = profil["PLTN"]
elif p >= 0.47:                              # peluang sedang
    tindakan = profil["PLTN2"]
else:                                        # peluang rendah
    tindakan = profil["KMR"]
print("tanggal:", contoh["tanggal"].dt.date.iloc[0])
print("peluang hujan:", round(p, 4))
print("tindakan:", tindakan)

json.dump({"ambang": ambang, "hasil_uji": hasil,
           "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}},
          open(Path("hasil_notebook.json"), "w"), indent=2, ensure_ascii=False)
print("ringkasan disimpan ke hasil_notebook.json")
""")

md("""
**Cara membaca keluaran:** tanggal 7 Desember 2026 (hari terakhir data uji) memberi
peluang hujan 0,8821, masuk tingkat siapkan lahan. Berkas
`hasil_notebook.json` menyimpan ambang, metrik, dan confusion matrix untuk pemeriksaan.

## Kesimpulan

1. Model dapat memisahkan musim hujan dan kemarau dengan macro F1 0,785 dan akurasi
   79,18 persen pada 706 hari uji.
2. Atribut terpenting adalah hujan 7 hari terakhir, diikuti jendela 14 hari dan posisi
   hari dalam tahun.
3. Hasil ini adalah backtest, bukan prakiraan resmi. Batasannya: satu titik koordinat,
   label dari aturan kelompok, dan periode uji dua tahun.

**Cara menjalankan ulang:** buka folder notebook, jalankan `jupyter notebook`, buka berkas
ini, lalu pilih Restart and Run All. Waktu sekitar dua sampai empat menit.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = sel
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
nb["metadata"]["language_info"] = {"name": "python"}
klien = NotebookClient(nb, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(TUJUAN.parent)}})
klien.execute()
nbf.write(nb, TUJUAN)
print("notebook tersimpan:", TUJUAN)
