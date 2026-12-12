"""Menyiapkan angka ringkas untuk laporan dari hasil eksperimen."""
from pathlib import Path
import json

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
r = json.load(open(BASE / "hasil/ringkasan.json", encoding="utf-8"))
uji = pd.read_csv(BASE / "hasil/prediksi_backtest_2025_2026.csv", parse_dates=["tanggal"])
d = pd.read_csv(BASE / "data/dataset_cuaca_padang_2020_2026_revisi1.csv", parse_dates=["tanggal"])

cm = r["hasil_model"]["Random Forest"]["confusion_matrix"]
tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
n_hujan = tn + fp + fn + tp - (tn + fp)

tambah = {
    "label_hujan": r["hari_hujan"],
    "label_kemarau": r["hari_kemarau"],
    "uji_hujan": int((uji["musim"] == 1).sum()),
    "uji_kemarau": int((uji["musim"] == 0).sum()),
    "cm": cm,
    "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    "uji_total": len(uji),
    "tanggal_awal": str(d["tanggal"].min().date()),
    "tanggal_akhir": str(d["tanggal"].max().date()),
    "bulan_data": len(d),
}
cv = r["validasi_lipatan"]
import statistics as st
tambah["cv_rata_f1"] = round(st.mean(x["macro_f1"] for x in cv), 4)
tambah["cv_simpangan_f1"] = round(st.stdev(x["macro_f1"] for x in cv), 4)
tambah["cv_rata_bal"] = round(st.mean(x["balanced_accuracy"] for x in cv), 4)
tambah["cv_simpangan_bal"] = round(st.stdev(x["balanced_accuracy"] for x in cv), 4)
tambah["jumlah_uji_kemarau"] = int((uji["musim"] == 0).sum())

json.dump(tambah, open(BASE / "hasil/angka_laporan.json", "w", encoding="utf-8"), indent=2)
print(json.dumps(tambah, indent=2))
