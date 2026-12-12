"""Menggambar ulang grafik laporan tanpa judul di dalam gambar."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import TimeSeriesSplit, cross_val_predict

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "kode"))
from eksperimen import KALENDER, CUACA, beri_label, muat, siapkan  # noqa: E402

G = BASE / "grafik"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--",
                     "axes.spines.top": False, "axes.spines.right": False})

R = json.load(open(BASE / "hasil/ringkasan.json", encoding="utf-8"))
A = json.load(open(BASE / "hasil/angka_laporan.json", encoding="utf-8"))
df = pd.read_csv(BASE / "data/dataset_cuaca_padang_2020_2026_revisi1.csv", parse_dates=["tanggal"])

# 1. hujan bulanan
bulan = df.groupby("bulan")["curah_hujan_mm"].mean()
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(bulan.index, bulan.values, color="#3b6ea5", width=0.65)
ax.set_xticks(range(1, 13))
ax.set_xlabel("Bulan")
ax.set_ylabel("Curah hujan rata-rata (mm)")
ax.set_ylim(0, bulan.max() * 1.22)
for x, y in zip(bulan.index, bulan.values):
    ax.text(x, y + bulan.max() * 0.035, f"{y:.1f}".replace(".", ","), ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(G / "01_curah_hujan_bulanan.png", dpi=200)
plt.close(fig)

# 2. sebaran label
n_h, n_k = int(A["label_hujan"]), int(A["label_kemarau"])
fig, ax = plt.subplots(figsize=(5.0, 3.2))
batang = ax.bar(["Kemarau (0)", "Hujan (1)"], [n_k, n_h], color=["#c9a227", "#3f7d4f"], width=0.5)
for b, v in zip(batang, [n_k, n_h]):
    ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v}", ha="center", fontsize=9)
ax.set_ylabel("Jumlah hari")
ax.set_ylim(0, n_h * 1.18)
fig.tight_layout()
fig.savefig(G / "02_sebaran_label.png", dpi=200)
plt.close(fig)

# 3. confusion matrix
cm = np.array([[A["tn"], A["fp"]], [A["fn"], A["tp"]]])
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
ax.grid(False)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                color="white" if cm[i, j] > cm.max() * 0.55 else "black")
ax.set_xticks([0, 1], ["Kemarau", "Hujan"])
ax.set_yticks([0, 1], ["Kemarau", "Hujan"])
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
fig.tight_layout()
fig.savefig(G / "03_confusion_matrix.png", dpi=200)
plt.close(fig)

# data latih dan uji
siap = siapkan(beri_label(muat())[0])
latih = siap[siap["tanggal"] <= "2024-12-20"]
uji = siap[siap["tanggal"] >= "2025-01-01"]
kolom = KALENDER + CUACA
Xa, ya = latih[kolom], latih["musim"].astype(int)

# 4. kurva threshold dari prediksi out-of-fold
lipatan = TimeSeriesSplit(n_splits=4, gap=20)
model_cv = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4,
                                  max_features="sqrt", class_weight="balanced_subsample",
                                  random_state=42, n_jobs=-1)
oof = np.full(len(ya), np.nan)
for idx_latih, idx_uji in lipatan.split(Xa):
    m = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4,
                               max_features="sqrt", class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1).fit(Xa.iloc[idx_latih], ya.iloc[idx_latih])
    oof[idx_uji] = m.predict_proba(Xa.iloc[idx_uji])[:, 1]
pakai = ~np.isnan(oof)
oof, ya_oof = oof[pakai], ya[pakai]
ambang = np.arange(0.30, 0.71, 0.01)
f1 = []
for t in ambang:
    pred = (oof >= t).astype(int)
    from sklearn.metrics import f1_score
    f1.append(f1_score(ya_oof, pred, average="macro"))
fig, ax = plt.subplots(figsize=(6.0, 3.2))
ax.plot(ambang, f1, color="#2f4b7c")
terbaik = ambang[int(np.argmax(f1))]
ax.axvline(terbaik, color="#c0392b", linestyle="--", linewidth=1)
ax.annotate(f"Ambang {terbaik:.2f}".replace(".", ","), xy=(terbaik, max(f1)),
            xytext=(terbaik + 0.04, max(f1) - 0.012), fontsize=8, color="#c0392b")
ax.set_xlabel("Ambang probabilitas hujan")
ax.set_ylabel("Macro F1 pada data latih")
fig.tight_layout()
fig.savefig(G / "06_threshold.png", dpi=200)
plt.close(fig)

# 5. atribut penting
model = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=4,
                               max_features="sqrt", class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1).fit(Xa, ya)
penting = pd.Series(model.feature_importances_, index=kolom).sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.barh(range(len(penting))[::-1], penting.values, color="#3b6ea5")
ax.set_yticks(range(len(penting))[::-1], [k.replace("_", " ") for k in penting.index])
ax.set_xlabel("Kontribusi terhadap penurunan ketidakmurnian")
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(G / "05_feature_importance.png", dpi=200)
plt.close(fig)

# 6. kurva gain dari prediksi uji
d = pd.read_csv(BASE / "hasil/prediksi_backtest_2025_2026.csv")
d = d.sort_values("prob", ascending=False).reset_index(drop=True)
positif = d["musim"].sum()
tangkap = d["musim"].cumsum().values
porsi = np.arange(1, len(d) + 1) / len(d)
fig, ax = plt.subplots(figsize=(6.0, 3.3))
ax.plot(porsi * 100, tangkap / positif * 100, color="#2f4b7c", label="Model")
ax.plot([0, 100], [0, 100], color="#999999", linestyle="--", label="Acak")
ax.set_xlabel("Persentase hari yang diperiksa")
ax.set_ylabel("Persentase hari hujan tertangkap")
ax.legend(frameon=False)
ax.set_xlim(0, 100)
ax.set_ylim(0, 101)
fig.tight_layout()
fig.savefig(G / "11_kurva_gain.png", dpi=200)
plt.close(fig)

print("grafik digambar ulang: 6 berkas")
