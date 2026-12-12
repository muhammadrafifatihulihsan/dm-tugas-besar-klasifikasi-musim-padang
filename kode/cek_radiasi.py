"""Memeriksa perbedaan kolom radiasi antara dataset scraping dan dataset dump."""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
baru = pd.read_csv(BASE / "data/dataset_cuaca_padang_2020_2026_revisi1.csv", parse_dates=["tanggal"])
lama = pd.read_csv(BASE.parent.parent / "dump/dataset_cuaca_padang_2020_2026_id (1).csv")
lama["tanggal"] = pd.to_datetime(lama["tanggal"], format="%m/%d/%Y")
g = baru.merge(lama, on="tanggal", suffixes=("_b", "_l"))
a = g["radiasi_matahari_mj_m2_b"]
b = g["radiasi_matahari_mj_m2_l"]
print(f"baru: min {a.min():.2f} rata {a.mean():.2f} maks {a.max():.2f}")
print(f"lama: min {b.min():.2f} rata {b.mean():.2f} maks {b.max():.2f}")
print(f"rasio rata-rata {(b / a).mean():.3f} | korelasi {a.corr(b):.4f}")
print(g[["tanggal", "radiasi_matahari_mj_m2_b", "radiasi_matahari_mj_m2_l"]].head(8).to_string(index=False))
