"""Uji tambahan: kedalaman pohon 12 dan ambang 0,50 pada data uji."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE / "kode"))
from eksperimen import muat, beri_label, siapkan, KALENDER, CUACA

df = siapkan(beri_label(muat())[0])
latih = df[df["tanggal"] <= "2024-12-20"]
uji = df[df["tanggal"] >= "2025-01-01"]
f = KALENDER + CUACA
Xa, ya = latih[f], latih["musim"].astype(int)
Xb, yb = uji[f], uji["musim"].astype(int)

hasil = {}
for kedalaman in (8, 12):
    m = RandomForestClassifier(n_estimators=300, max_depth=kedalaman, min_samples_leaf=4,
                               max_features="sqrt", class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1).fit(Xa, ya)
    p = m.predict_proba(Xb)[:, 1]
    for ambang in (0.47, 0.50):
        pr = (p >= ambang).astype(int)
        hasil[f"depth{kedalaman}_ambang{ambang}"] = {
            "accuracy": round(float(accuracy_score(yb, pr)), 4),
            "macro_f1": round(float(f1_score(yb, pr, average="macro")), 4),
        }
json.dump(hasil, open(BASE / "hasil/uji_tambahan.json", "w"), indent=2)
print(json.dumps(hasil, indent=2))
