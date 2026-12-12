"""Membandingkan dataset hasil scraping dengan dataset di folder dump."""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
baru = pd.read_csv(BASE / "data/dataset_cuaca_padang_2020_2026_revisi1.csv", parse_dates=["tanggal"])
lama = pd.read_csv(BASE.parent.parent / "dump/dataset_cuaca_padang_2020_2026_id (1).csv")
lama["tanggal"] = pd.to_datetime(lama["tanggal"], format="%m/%d/%Y")

gab = baru.merge(lama, on="tanggal", suffixes=("_baru", "_lama"))
print(f"baris baru {len(baru)} | lama {len(lama)} | irisan {len(gab)}")
for kolom in ("curah_hujan_mm", "suhu_rata_rata_c", "kelembapan_relatif_persen",
              "radiasi_matahari_mj_m2"):
    selisih = (gab[f"{kolom}_baru"] - gab[f"{kolom}_lama"]).abs()
    print(f"{kolom}: selisih maksimum {selisih.max():.4f}, baris berbeda {int((selisih > 0.01).sum())}")
