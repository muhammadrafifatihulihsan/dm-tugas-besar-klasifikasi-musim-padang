"""Menggambar diagram alur penelitian dalam bentuk vertikal agar mudah dibaca."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = Path(__file__).resolve().parent.parent
tujuan = BASE / "grafik/10_alur_penelitian.png"

langkah = [
    ("1", "Pengambilan data NASA POWER"),
    ("2", "Pembersihan dan pelabelan dasarian"),
    ("3", "Rekayasa fitur kalender dan jendela"),
    ("4", "Pembagian kronologis dan purge gap"),
    ("5", "Pelatihan dan validasi silang"),
    ("6", "Backtest 2025-2026 dan perkiraan 2027"),
]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 10})
fig, ax = plt.subplots(figsize=(5.4, 8.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6 * 1.55)
ax.axis("off")

tinggi = 1.15
for i, (nomor, teks) in enumerate(langkah):
    y = (len(langkah) - 1 - i) * 1.55 + 0.2
    kotak = FancyBboxPatch((0.4, y), 9.2, tinggi, boxstyle="round,pad=0.02,rounding_size=0.12",
                          linewidth=1.1, edgecolor="#1f3b57", facecolor="#eef3f8")
    ax.add_patch(kotak)
    ax.text(1.15, y + tinggi / 2, nomor, ha="center", va="center", fontsize=12, fontweight="bold",
            color="#1f3b57")
    ax.text(1.95, y + tinggi / 2, teks, ha="left", va="center", fontsize=10, color="#111111")
    if i < len(langkah) - 1:
        panah = FancyArrowPatch((5.0, y), (5.0, y - 0.4), arrowstyle="-|>", mutation_scale=12,
                                linewidth=1.1, color="#1f3b57")
        ax.add_patch(panah)

fig.tight_layout()
fig.savefig(tujuan, dpi=220, bbox_inches="tight")
print("tersimpan:", tujuan)
