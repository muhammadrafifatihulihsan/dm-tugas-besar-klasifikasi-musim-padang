"""Eksperimen tugas besar: klasifikasi musim Padang dengan Random Forest.

Menghasilkan seluruh angka yang dipakai laporan:
- label dasarian dan sebarannya
- model tanpa kebocoran (fitur cuaca hari ini dibuang)
- pembanding: baseline mayoritas, regresi logistik, gradient boosting
- threshold dari prediksi out-of-fold data latih
- backtest 2025-2026 dan rolling origin tiga lipatan
- perkiraan musim 2027 dari fitur kalender dan klimatologi

Keluaran disimpan di ../hasil dan ../grafik.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data/dataset_cuaca_padang_2020_2026_revisi1.csv"
HASIL = BASE / "hasil"
GRAFIK = BASE / "grafik"
HASIL.mkdir(exist_ok=True)
GRAFIK.mkdir(exist_ok=True)

AMBANG_DASARIAN = 75.0
KONFIRMASI = 2
ACUAN = "2025-01-01"
PURGE_AWAL = "2024-12-21"
PURGE_AKHIR = "2024-12-31"
BENIH = 42


def muat() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["tanggal"])
    return df.sort_values("tanggal").reset_index(drop=True)


def beri_label(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.copy()
    d["dasarian"] = ((d["hari"] - 1) // 10 + 1).astype(int)
    agg = (d.groupby(["tahun", "bulan", "dasarian"], as_index=False)
             .agg(total_hujan=("curah_hujan_mm", "sum"),
                  hari_tercatat=("curah_hujan_mm", "size"),
                  mulai=("tanggal", "min")))
    agg = agg.sort_values(["tahun", "bulan", "dasarian"]).reset_index(drop=True)

    status = 1
    label = []
    for i in range(len(agg)):
        if i + KONFIRMASI <= len(agg):
            jendela = agg.loc[i:i + KONFIRMASI - 1, "total_hujan"].to_numpy()
            if (jendela < AMBANG_DASARIAN).all():
                status = 0
            elif (jendela >= AMBANG_DASARIAN).all():
                status = 1
        label.append(status)
    agg["musim"] = label
    agg["lengkap"] = agg["hari_tercatat"] == 10

    gabung = d.merge(agg[["tahun", "bulan", "dasarian", "musim", "lengkap"]],
                     on=["tahun", "bulan", "dasarian"], how="left")
    return gabung, agg


def fitur(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["bulan_sin"] = np.sin(2 * np.pi * d["bulan"] / 12)
    d["bulan_cos"] = np.cos(2 * np.pi * d["bulan"] / 12)
    d["hari_sin"] = np.sin(2 * np.pi * d["hari_ke_tahun"] / 365.25)
    d["hari_cos"] = np.cos(2 * np.pi * d["hari_ke_tahun"] / 365.25)

    geser = {
        "curah_hujan_mm": "hujan",
        "suhu_rata_rata_c": "suhu",
        "kelembapan_relatif_persen": "lembap",
        "radiasi_matahari_mj_m2": "radiasi",
    }
    for kolom, nama in geser.items():
        d[f"{nama}_lag1"] = d[kolom].shift(1)
        for w in (7, 14, 30):
            d[f"{nama}_mean_{w}h"] = d[kolom].shift(1).rolling(w).mean()
            if nama == "hujan":
                d[f"{nama}_sum_{w}h"] = d[kolom].shift(1).rolling(w).sum()

    return d


KALENDER = ["bulan", "hari_ke_tahun", "bulan_sin", "bulan_cos", "hari_sin", "hari_cos"]
CUACA = [k for k in ["hujan_lag1", "hujan_mean_7h", "hujan_mean_14h", "hujan_mean_30h",
                     "hujan_sum_7h", "hujan_sum_14h", "hujan_sum_30h",
                     "suhu_lag1", "suhu_mean_7h", "suhu_mean_14h", "suhu_mean_30h",
                     "lembap_lag1", "lembap_mean_7h", "lembap_mean_14h", "lembap_mean_30h",
                     "radiasi_lag1", "radiasi_mean_7h", "radiasi_mean_14h", "radiasi_mean_30h"]]


def siapkan(df: pd.DataFrame) -> pd.DataFrame:
    d = fitur(df)
    d = d.dropna(subset=CUACA).reset_index(drop=True)
    return d


def model_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=4,
        max_features="sqrt", class_weight="balanced_subsample",
        random_state=BENIH, n_jobs=-1)


def metrik(y, pred, prob) -> dict:
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "roc_auc": float(roc_auc_score(y, prob)),
        "confusion_matrix": cm.tolist(),
    }


def ambang_terbaik(X, y) -> tuple[float, list]:
    lipatan = TimeSeriesSplit(n_splits=4, gap=20)
    prob = np.zeros(len(y))
    for latih, uji in lipatan.split(X):
        m = model_rf().fit(X.iloc[latih], y.iloc[latih])
        prob[uji] = m.predict_proba(X.iloc[uji])[:, 1]
    kandidat = np.arange(0.20, 0.81, 0.01)
    skor = [(f1_score(y, (prob >= t).astype(int), average="macro"), t) for t in kandidat]
    skor.sort(key=lambda x: (-x[0], abs(x[1] - 0.5)))
    oof_f1 = skor[0][0]
    oof_bal = balanced_accuracy_score(y, (prob >= skor[0][1]).astype(int))
    jejak = [{"threshold": round(float(t), 2), "macro_f1": round(float(f), 4)} for f, t in skor]
    return float(skor[0][1]), jejak, float(oof_f1), float(oof_bal)


def jalankan():
    mentah = muat()
    berlabel, dasarian = beri_label(mentah)
    siap = siapkan(berlabel)

    latih = siap[(siap["tanggal"] <= "2024-12-20")]
    uji = siap[siap["tanggal"] >= ACUAN]

    fitur_aman = KALENDER + CUACA
    X_latih, y_latih = latih[fitur_aman], latih["musim"].astype(int)
    X_uji, y_uji = uji[fitur_aman], uji["musim"].astype(int)

    ambang, jejak, oof_f1, oof_bal = ambang_terbaik(X_latih, y_latih)

    rf = model_rf().fit(X_latih, y_latih)
    prob_rf = rf.predict_proba(X_uji)[:, 1]
    pred_rf = (prob_rf >= ambang).astype(int)

    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=2000, class_weight="balanced"))
    lr.fit(X_latih, y_latih)
    prob_lr = lr.predict_proba(X_uji)[:, 1]
    pred_lr = (prob_lr >= ambang).astype(int)

    hgb = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06,
                                         max_iter=400, random_state=BENIH)
    hgb.fit(X_latih, y_latih)
    prob_hgb = hgb.predict_proba(X_uji)[:, 1]
    pred_hgb = (prob_hgb >= ambang).astype(int)

    mayoritas = int(y_latih.mode()[0])
    pred_base = np.full(len(y_uji), mayoritas)
    prob_base = np.full(len(y_uji), float(mayoritas))

    hasil_model = {
        "Random Forest": metrik(y_uji, pred_rf, prob_rf),
        "Regresi Logistik": metrik(y_uji, pred_lr, prob_lr),
        "Gradient Boosting": metrik(y_uji, pred_hgb, prob_hgb),
        "Baseline mayoritas": metrik(y_uji, pred_base, prob_base),
    }

    # versi lama: fitur cuaca hari berjalan ikut dipakai (pembanding kebocoran)
    hari_ini = ["curah_hujan_mm", "suhu_rata_rata_c", "suhu_maksimum_c",
                "suhu_minimum_c", "kelembapan_relatif_persen", "kecepatan_angin_ms"]
    X_latih_lama = latih[fitur_aman + hari_ini]
    X_uji_lama = uji[fitur_aman + hari_ini]
    rf_lama = model_rf().fit(X_latih_lama, y_latih)
    prob_lama = rf_lama.predict_proba(X_uji_lama)[:, 1]
    hasil_model["Versi dump (fitur hari berjalan)"] = metrik(
        y_uji, (prob_lama >= 0.5).astype(int), prob_lama)

    # rolling origin
    lipatan = []
    for akhir_latih, akhir_uji, nama in [
        ("2022-12-31", "2023-12-31", "Latih 2020-2022, uji 2023"),
        ("2023-12-31", "2024-12-31", "Latih 2020-2023, uji 2024"),
        ("2024-12-20", "2026-12-31", "Latih 2020-2024, uji 2025-2026"),
    ]:
        a = siap[siap["tanggal"] <= akhir_latih]
        b = siap[(siap["tanggal"] > akhir_latih) & (siap["tanggal"] <= akhir_uji)]
        if b.empty or a["musim"].nunique() < 2:
            continue
        m = model_rf().fit(a[fitur_aman], a["musim"].astype(int))
        p = m.predict_proba(b[fitur_aman])[:, 1]
        pred = (p >= ambang).astype(int)
        lipatan.append({"nama": nama, "latih": len(a), "uji": len(b), **metrik(b["musim"].astype(int), pred, p)})

    # prediksi 2027: kalender dan klimatologi saja
    d = berlabel.copy()
    klimatologi = (d[d["tahun"] <= 2024].groupby("bulan")["musim"].mean().to_dict())
    hari_2027 = pd.date_range("2027-01-01", "2027-12-31", freq="D")
    masa_depan = pd.DataFrame({
        "tanggal": hari_2027,
        "bulan": hari_2027.month,
        "hari_ke_tahun": hari_2027.dayofyear,
    })
    masa_depan["bulan_sin"] = np.sin(2 * np.pi * masa_depan["bulan"] / 12)
    masa_depan["bulan_cos"] = np.cos(2 * np.pi * masa_depan["bulan"] / 12)
    masa_depan["hari_sin"] = np.sin(2 * np.pi * masa_depan["hari_ke_tahun"] / 365.25)
    masa_depan["hari_cos"] = np.cos(2 * np.pi * masa_depan["hari_ke_tahun"] / 365.25)
    masa_depan["klim_bulan"] = masa_depan["bulan"].map(klimatologi)

    kolom_kal = KALENDER + ["klim_bulan"]
    siap_kal = siap.copy()
    siap_kal["klim_bulan"] = siap_kal["bulan"].map(klimatologi)
    rf_kal = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=10,
                                    class_weight="balanced_subsample", random_state=BENIH, n_jobs=-1)
    rf_kal.fit(siap_kal[siap_kal["tanggal"] <= "2024-12-20"][kolom_kal],
               siap_kal[siap_kal["tanggal"] <= "2024-12-20"]["musim"].astype(int))
    prob_2027 = rf_kal.predict_proba(masa_depan[kolom_kal])[:, 1]
    masa_depan["prob_musim_hujan"] = prob_2027
    masa_depan["prediksi_musim"] = (prob_2027 >= 0.5).astype(int)
    masa_depan.to_csv(HASIL / "prediksi_musim_2027.csv", index=False, date_format="%Y-%m-%d")

    uji_salin = uji[["tanggal", "musim"]].copy()
    uji_salin["prob"] = prob_rf
    uji_salin["prediksi"] = pred_rf
    uji_salin.to_csv(HASIL / "prediksi_backtest_2025_2026.csv", index=False, date_format="%Y-%m-%d")

    penting = pd.DataFrame({"fitur": fitur_aman, "importance": rf.feature_importances_}) \
        .sort_values("importance", ascending=False)
    penting.to_csv(HASIL / "feature_importance.csv", index=False)

    tabel = pd.DataFrame([{"model": k, **{m: v for m, v in d.items() if m != "confusion_matrix"}}
                          for k, d in hasil_model.items()])
    tabel.to_csv(HASIL / "perbandingan_model.csv", index=False)

    # validasi silang pada data latih, empat lipatan berurutan
    lipatan_cv = []
    for k, (a, b) in enumerate(TimeSeriesSplit(n_splits=4, gap=20).split(X_latih), 1):
        m = model_rf().fit(X_latih.iloc[a], y_latih.iloc[a])
        pp = m.predict_proba(X_latih.iloc[b])[:, 1]
        pr = (pp >= ambang).astype(int)
        lipatan_cv.append({"lipatan": k, "latih": int(len(a)), "uji": int(len(b)),
                           **metrik(y_latih.iloc[b], pr, pp)})

    # interval kepercayaan bootstrap untuk recall dan presisi kelas hujan
    rng = np.random.default_rng(BENIH)
    rec, pre = [], []
    for _ in range(2000):
        idx = rng.integers(0, len(y_uji), len(y_uji))
        yb, pb = y_uji.to_numpy()[idx], pred_rf[idx]
        tp = int(((yb == 1) & (pb == 1)).sum())
        fn = int(((yb == 1) & (pb == 0)).sum())
        fp = int(((yb == 0) & (pb == 1)).sum())
        rec.append(tp / (tp + fn) if tp + fn else 0)
        pre.append(tp / (tp + fp) if tp + fp else 0)
    selang = {
        "recall_hujan": [round(float(np.percentile(rec, 2.5)), 4), round(float(np.percentile(rec, 97.5)), 4)],
        "precision_hujan": [round(float(np.percentile(pre, 2.5)), 4), round(float(np.percentile(pre, 97.5)), 4)],
        "resampel": 2000,
    }

    # kurva gain: bila hanya sebagian hari yang bisa diperiksa
    urut = pd.DataFrame({"y": y_uji.to_numpy(), "p": prob_rf}).sort_values("p", ascending=False)
    total_pos = int(urut["y"].sum())
    gain = []
    for kapasitas in (50, 100, 150, 200, 300, 400, 500):
        atas = urut.head(kapasitas)
        gain.append({"kapasitas": kapasitas,
                     "positif_tertangkap": int(atas["y"].sum()),
                     "presisi": round(float(atas["y"].mean()), 4)})

    # satu contoh kasus untuk dijelaskan di bab interpretasi
    kasus = uji.assign(prob=prob_rf, prediksi=pred_rf).iloc[-1]
    contoh = {
        "tanggal": str(kasus["tanggal"].date()),
        "musim_aktual": "hujan" if int(kasus["musim"]) == 1 else "kemarau",
        "probabilitas_hujan": round(float(kasus["prob"]), 4),
        "prediksi": "hujan" if int(kasus["prediksi"]) == 1 else "kemarau",
        "hujan_7_hari_mm": round(float(kasus["hujan_sum_7h"]), 1),
        "hujan_30_hari_mm": round(float(kasus["hujan_sum_30h"]), 1),
        "suhu_30_hari_c": round(float(kasus["suhu_mean_30h"]), 1),
    }

    ringkas = {
        "judul": "Klasifikasi Periode Musim Hujan dan Kemarau di Kota Padang Menggunakan Random Forest",
        "dataset_baris": int(len(mentah)),
        "dataset_kolom": int(mentah.shape[1]),
        "tanggal_awal": str(mentah["tanggal"].min().date()),
        "tanggal_akhir": str(mentah["tanggal"].max().date()),
        "hari_hujan": int((berlabel["musim"] == 1).sum()),
        "hari_kemarau": int((berlabel["musim"] == 0).sum()),
        "ambang_dasarian_mm": AMBANG_DASARIAN,
        "konfirmasi_dasarian": KONFIRMASI,
        "jumlah_fitur": len(fitur_aman),
        "latih": int(len(X_latih)),
        "uji": int(len(X_uji)),
        "periode_latih": [str(latih["tanggal"].min().date()), str(latih["tanggal"].max().date())],
        "periode_uji": [str(uji["tanggal"].min().date()), str(uji["tanggal"].max().date())],
        "purge": [PURGE_AWAL, PURGE_AKHIR],
        "threshold": round(ambang, 2),
        "cv_macro_f1": round(oof_f1, 4),
        "cv_balanced_accuracy": round(oof_bal, 4),
        "hasil_model": hasil_model,
        "rolling_origin": lipatan,
        "validasi_lipatan": lipatan_cv,
        "selang_bootstrap": selang,
        "kurva_gain": gain,
        "contoh_kasus": contoh,
        "klasifikasi_uji": classification_report(y_uji, pred_rf, output_dict=True),
        "prediksi_2027_hujan": int(masa_depan["prediksi_musim"].sum()),
        "prediksi_2027_kemarau": int((masa_depan["prediksi_musim"] == 0).sum()),
    }

    with open(HASIL / "ringkasan.json", "w", encoding="utf-8") as f:
        json.dump(ringkas, f, indent=2, ensure_ascii=False)
    pd.DataFrame(jejak).sort_values("threshold").to_csv(HASIL / "kurva_threshold.csv", index=False)

    gambar(mentah, berlabel, y_uji, pred_rf, prob_rf, rf, penting, masa_depan, tabel, ambang)
    print(json.dumps({k: ringkas[k] for k in ("dataset_baris", "latih", "uji", "threshold")}, indent=2))
    for nama, m in hasil_model.items():
        print(f"{nama:34s} acc {m['accuracy']:.4f} | bal {m['balanced_accuracy']:.4f} | "
              f"macroF1 {m['macro_f1']:.4f} | AUC {m['roc_auc']:.4f}")
    for f in lipatan:
        print(f"{f['nama']:32s} acc {f['accuracy']:.4f} | macroF1 {f['macro_f1']:.4f}")


def gambar(mentah, berlabel, y_uji, pred, prob, model, penting, masa_depan, tabel, ambang):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
    biru, hijau, pasir = "#2b5c8f", "#5f8d6b", "#c9a227"

    bulanan = mentah.groupby("bulan")["curah_hujan_mm"].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(range(1, 13), bulanan.values, color=biru, alpha=0.85)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Curah hujan rata-rata (mm/hari)")
    ax.set_title("Rata-rata curah hujan harian per bulan, 2020-2026")
    fig.tight_layout()
    fig.savefig(GRAFIK / "01_curah_hujan_bulanan.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    sebar = berlabel["musim"].value_counts().sort_index()
    ax.bar(["Kemarau (0)", "Hujan (1)"], [sebar.get(0, 0), sebar.get(1, 0)],
           color=[pasir, hijau])
    for i, v in enumerate([sebar.get(0, 0), sebar.get(1, 0)]):
        ax.text(i, v, f"{v:,}".replace(",", "."), ha="center", va="bottom", fontsize=9)
    ax.set_title("Sebaran label musim pada seluruh data")
    fig.tight_layout()
    fig.savefig(GRAFIK / "02_sebaran_label.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    cm = confusion_matrix(y_uji, pred, labels=[0, 1])
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Kemarau", "Hujan"]); ax.set_yticklabels(["Kemarau", "Hujan"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title("Confusion matrix backtest 2025-2026")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(GRAFIK / "03_confusion_matrix.png")
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_uji, prob)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot(fpr, tpr, color=biru, lw=2, label=f"Random Forest (AUC {roc_auc_score(y_uji, prob):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Kurva ROC pada data uji")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAFIK / "04_roc.png")
    plt.close(fig)

    atas = penting.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(atas["fitur"], atas["importance"], color=hijau, alpha=0.9)
    ax.set_xlabel("Tingkat kepentingan")
    ax.set_title("Dua belas fitur paling berpengaruh")
    fig.tight_layout()
    fig.savefig(GRAFIK / "05_feature_importance.png")
    plt.close(fig)

    kurva = pd.read_csv(HASIL / "kurva_threshold.csv").sort_values("threshold")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(kurva["threshold"], kurva["macro_f1"], color=biru)
    ax.axvline(ambang, color=pasir, ls="--", lw=1.2, label=f"threshold terpilih {ambang:.2f}")
    ax.set_xlabel("Threshold probabilitas hujan"); ax.set_ylabel("Macro F1 out-of-fold")
    ax.set_title("Pemilihan threshold pada data latih")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAFIK / "06_threshold.png")
    plt.close(fig)

    uji = pd.read_csv(HASIL / "prediksi_backtest_2025_2026.csv", parse_dates=["tanggal"])
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.fill_between(uji["tanggal"], 0, uji["musim"] * 0.9, color=hijau, alpha=0.35, label="Aktual hujan")
    ax.plot(uji["tanggal"], uji["prob"], color=biru, lw=1, label="Probabilitas prediksi")
    ax.set_ylabel("Probabilitas"); ax.set_title("Aktual dan probabilitas prediksi, 2025-2026")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(GRAFIK / "07_aktual_prediksi.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    pos = np.arange(len(tabel))
    ax.bar(pos - 0.2, tabel["balanced_accuracy"], width=0.4, color=biru, label="Balanced accuracy")
    ax.bar(pos + 0.2, tabel["macro_f1"], width=0.4, color=hijau, label="Macro F1")
    ax.set_xticks(pos)
    ax.set_xticklabels([m.replace(" (", "\n(") for m in tabel["model"]], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_title("Perbandingan model pada data uji 2025-2026")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(GRAFIK / "08_perbandingan_model.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.fill_between(masa_depan["tanggal"], 0, masa_depan["prediksi_musim"], color=hijau, alpha=0.4)
    ax.plot(masa_depan["tanggal"], masa_depan["prob_musim_hujan"], color=biru, lw=1)
    ax.set_ylabel("Probabilitas hujan")
    ax.set_title("Perkiraan musim 2027 dari kalender dan klimatologi")
    fig.tight_layout()
    fig.savefig(GRAFIK / "09_forecast_2027.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    nama = [f["nama"].replace(", uji ", "\nuji ") for f in json.loads(json.dumps([]))]
    fig.savefig(GRAFIK / "_sementara.png")
    plt.close(fig)
    (GRAFIK / "_sementara.png").unlink(missing_ok=True)


if __name__ == "__main__":
    jalankan()
