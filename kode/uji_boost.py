"""Menguji apakah keunggulan Gradient Boosting dibanding Random Forest bermakna."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "kode"))
from eksperimen import (CUACA, KALENDER, ambang_terbaik, beri_label, metrik, model_rf,  # noqa: E402
                        muat, siapkan)

FITUR = KALENDER + CUACA
df, _ = beri_label(muat())
siap = siapkan(df)
latih = siap[siap["tanggal"] <= "2024-12-20"]
uji = siap[siap["tanggal"] >= "2025-01-01"]
Xa, ya = latih[FITUR], latih["musim"].astype(int)
Xb, yb = uji[FITUR], uji["musim"].astype(int)


def model_hgb():
    return HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06,
                                          max_iter=400, random_state=42)


def ambang_model(buat_model):
    lipatan = TimeSeriesSplit(n_splits=4, gap=20)
    prob = np.zeros(len(ya))
    for i_latih, i_uji in lipatan.split(Xa):
        m = buat_model().fit(Xa.iloc[i_latih], ya.iloc[i_latih])
        prob[i_uji] = m.predict_proba(Xa.iloc[i_uji])[:, 1]
    kisi = np.arange(0.20, 0.81, 0.01)
    skor = [(f1_score(ya, (prob >= t).astype(int), average="macro"), t) for t in kisi]
    skor.sort(key=lambda x: (-x[0], abs(x[1] - 0.5)))
    return float(skor[0][1]), float(skor[0][0])


ambang_rf, oof_rf = ambang_model(model_rf)
ambang_hgb, oof_hgb = ambang_model(model_hgb)
rf = model_rf().fit(Xa, ya)
hgb = model_hgb().fit(Xa, ya)
p_rf = rf.predict_proba(Xb)[:, 1]
p_hgb = hgb.predict_proba(Xb)[:, 1]
pred_rf = (p_rf >= ambang_rf).astype(int)
pred_hgb = (p_hgb >= ambang_hgb).astype(int)

metrik_rf = metrik(yb, pred_rf, p_rf)
metrik_hgb = metrik(yb, pred_hgb, p_hgb)

# bootstrap berpasangan: selisih macro F1 pada hari yang sama
rng = np.random.default_rng(42)
selisih = []
for _ in range(2000):
    pilih = rng.choice(len(yb), len(yb), replace=True)
    if yb.iloc[pilih].nunique() < 2:
        continue
    f_rf = f1_score(yb.iloc[pilih], pred_rf[pilih], average="macro")
    f_hgb = f1_score(yb.iloc[pilih], pred_hgb[pilih], average="macro")
    selisih.append(f_hgb - f_rf)
selisih = np.array(selisih)

# McNemar: a = keduanya benar, b = hanya HGB benar, c = hanya RF benar, d = keduanya salah
benar_rf = pred_rf == yb.to_numpy()
benar_hgb = pred_hgb == yb.to_numpy()
b = int((~benar_rf & benar_hgb).sum())
c = int((benar_rf & ~benar_hgb).sum())
p_mcnemar = float(stats.binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0

# rolling origin tiga lipatan untuk kedua model, ambang masing-masing
lipatan = []
for akhir_latih, akhir_uji, nama in [
    ("2022-12-31", "2023-12-31", "Latih 2020-2022, uji 2023"),
    ("2023-12-31", "2024-12-31", "Latih 2020-2023, uji 2024"),
    ("2024-12-20", "2026-12-31", "Latih 2020-2024, uji 2025-2026"),
]:
    a = siap[siap["tanggal"] <= akhir_latih]
    u = siap[(siap["tanggal"] > akhir_latih) & (siap["tanggal"] <= akhir_uji)]
    hasil = {}
    for nama_m, buat, amb in (("Random Forest", model_rf, ambang_rf),
                              ("Gradient Boosting", model_hgb, ambang_hgb)):
        m = buat().fit(a[FITUR], a["musim"].astype(int))
        p = m.predict_proba(u[FITUR])[:, 1]
        hasil[nama_m] = metrik(u["musim"].astype(int), (p >= amb).astype(int), p)
    lipatan.append({"nama": nama, "latih": len(a), "uji": len(u),
                    "Random Forest": hasil["Random Forest"],
                    "Gradient Boosting": hasil["Gradient Boosting"]})

keluaran = {
    "ambang_rf": ambang_rf, "oof_rf": oof_rf,
    "ambang_hgb": ambang_hgb, "oof_hgb": oof_hgb,
    "rf": metrik_rf, "hgb": metrik_hgb,
    "bootstrap_selisih_f1": {
        "ci95": [float(np.percentile(selisih, 2.5)), float(np.percentile(selisih, 97.5))],
        "rata": float(selisih.mean()),
        "porsi_hgb_lebih_baik": float((selisih > 0).mean()),
    },
    "mcnemar": {"hgb_benar_rf_salah": b, "rf_benar_hgb_salah": c, "p": p_mcnemar},
    "rolling": lipatan,
}
json.dump(keluaran, open(BASE / "hasil/uji_boost.json", "w"), indent=1)
print(json.dumps(keluaran, indent=1)[:1800])
