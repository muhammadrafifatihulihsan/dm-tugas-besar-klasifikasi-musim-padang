"""Mengambil data cuaca harian Padang dari API NASA POWER.

Parameter yang diambil sama dengan kolom dataset kelompok:
curah hujan, suhu rata-rata, suhu maksimum, suhu minimum, kelembapan,
kecepatan angin, arah angin, tekanan permukaan, dan radiasi matahari.

Contoh pemakaian:
    py -3.13 scrape_nasa_power.py --start 20200101 --end 20261209
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import pandas as pd
import requests

API = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETER = "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M,WS2M,WD2M,PS,ALLSKY_SFC_SW_DWN"
KOLOM = {
    "PRECTOTCORR": "curah_hujan_mm",
    "T2M": "suhu_rata_rata_c",
    "T2M_MAX": "suhu_maksimum_c",
    "T2M_MIN": "suhu_minimum_c",
    "RH2M": "kelembapan_relatif_persen",
    "WS2M": "kecepatan_angin_ms",
    "WD2M": "arah_angin_derajat",
    "PS": "tekanan_permukaan_kpa",
    "ALLSKY_SFC_SW_DWN": "radiasi_matahari_mj_m2",
}


def ambil(lintang: float, bujur: float, mulai: str, selesai: str) -> pd.DataFrame:
    tanya = {
        "parameters": PARAMETER,
        "community": "RE",
        "longitude": bujur,
        "latitude": lintang,
        "start": mulai,
        "end": selesai,
        "format": "CSV",
    }
    jawab = requests.get(API, params=tanya, timeout=120)
    jawab.raise_for_status()
    teks = jawab.text
    awal = teks.index("-END HEADER-") + len("-END HEADER-")
    df = pd.read_csv(io.StringIO(teks[awal:].strip()))

    df = df.rename(columns={"YEAR": "tahun", "MO": "bulan", "DY": "hari"})
    df["tanggal"] = pd.to_datetime(dict(year=df["tahun"], month=df["bulan"], day=df["hari"]))
    df["hari_ke_tahun"] = df["tanggal"].dt.dayofyear

    for kode, nama in KOLOM.items():
        if kode not in df.columns:
            raise KeyError(f"kolom {kode} tidak ada pada jawaban API")
        df[nama] = pd.to_numeric(df[kode], errors="coerce")

    # NASA mengirim radiasi dalam kWh/m2/hari, dataset kelompok memakai MJ/m2.
    # 1 kWh = 3,6 MJ, jadi dikalikan 3,6 supaya sama satuannya.
    df["radiasi_matahari_mj_m2"] = df["radiasi_matahari_mj_m2"] * 3.6

    urutan = ["tanggal", "tahun", "bulan", "hari", "hari_ke_tahun", *KOLOM.values()]
    df = df[urutan].sort_values("tanggal").reset_index(drop=True)

    # NASA memakai -999 untuk hari tanpa data
    nilai = df[list(KOLOM.values())]
    df = df[(nilai > -900).all(axis=1)].reset_index(drop=True)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lintang", type=float, default=-0.95)
    p.add_argument("--bujur", type=float, default=100.35)
    p.add_argument("--start", default="20200101")
    p.add_argument("--end", default="20261209")
    p.add_argument("--keluar", default="dataset_cuaca_padang_2020_2026_revisi1.csv")
    a = p.parse_args()

    df = ambil(a.lintang, a.bujur, a.start, a.end)
    tujuan = Path(a.keluar)
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(tujuan, index=False, date_format="%Y-%m-%d")
    print(f"baris {len(df)} | {df.tanggal.min().date()} sampai {df.tanggal.max().date()}")
    print(f"disimpan: {tujuan.resolve()}")


if __name__ == "__main__":
    main()
