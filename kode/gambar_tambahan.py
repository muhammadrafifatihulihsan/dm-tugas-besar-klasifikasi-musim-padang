"""Membuat dua gambar tambahan: alur penelitian dan kurva gain."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE = Path(__file__).resolve().parent.parent
G = BASE / "grafik"
G.mkdir(exist_ok=True)
biru, hijau, pasir = "#2b5c8f", "#5f8d6b", "#c9a227"

plt.rcParams.update({"font.size": 9, "figure.dpi": 170})

tahap = ["Pengambilan data\nNASA POWER", "Pembersihan dan\npelabelan dasarian",
         "Rekayasa fitur\nkalender dan jendela", "Pembagian kronologis\ndan purge gap",
         "Pelatihan dan\nvalidasi silang", "Backtest 2025-2026\ndan perkiraan 2027"]
fig, ax = plt.subplots(figsize=(6.6, 1.6))
ax.set_xlim(0, 6); ax.set_ylim(0, 1)
for i, teks in enumerate(tahap):
    kotak = FancyBboxPatch((i + 0.05, 0.22), 0.9, 0.56, boxstyle="round,pad=0.02,rounding_size=0.05",
                           linewidth=0.9, edgecolor="#333333", facecolor="#eef2f6")
    ax.add_patch(kotak)
    ax.text(i + 0.5, 0.5, teks, ha="center", va="center", fontsize=6.6)
    if i < 5:
        ax.annotate("", xy=(i + 1.03, 0.5), xytext=(i + 0.97, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"))
ax.axis("off")
fig.tight_layout()
fig.savefig(G / "10_alur_penelitian.png")
plt.close(fig)

d = json.load(open(BASE / "hasil/ringkasan.json", encoding="utf-8"))
angka = json.load(open(BASE / "hasil/angka_laporan.json", encoding="utf-8"))
gain = d["kurva_gain"]
kap = [0] + [g["kapasitas"] for g in gain]
tangkap = [0] + [g["positif_tertangkap"] for g in gain]
total = angka["uji_hujan"]
jumlah_uji = angka["uji_total"]
fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.plot(kap, tangkap, marker="o", color=biru, lw=1.8, label="Model")
ax.plot([0, max(kap)], [0, max(kap) * total / jumlah_uji], ls="--", color="#888888", lw=1, label="Acak")
ax.set_xlabel("Jumlah hari yang diperiksa")
ax.set_ylabel("Hari hujan yang tertangkap")
ax.set_title("Kurva gain: memeriksa hari dengan peluang tertinggi lebih dulu")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(G / "11_kurva_gain.png")
plt.close(fig)
print("selesai")
