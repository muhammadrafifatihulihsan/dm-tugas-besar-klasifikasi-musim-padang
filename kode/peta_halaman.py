"""Menghitung nomor halaman tiap caption lalu menyimpannya untuk daftar tabel dan gambar."""
import json
import re
from pathlib import Path

import pymupdf
from docx import Document

BASE = Path(__file__).resolve().parent.parent
DOCX = BASE.parent / "presentasi" / "laporan" / "Laporan_Akhir_TugasBesar_DataMining.docx"
PDF = DOCX.with_suffix(".pdf")
PETA = BASE / "hasil" / "peta_halaman.json"

doc = Document(DOCX)
caps = [p.text.strip() for p in doc.paragraphs
        if re.match(r"^(Tabel|Gambar) \d+\.", p.text.strip()) and "	" not in p.text]

pdf = pymupdf.open(PDF)
halaman = [re.sub(r"\s+", "", p.get_text()) for p in pdf]

mulai = 0
for i, p in enumerate(pdf):
    teks = p.get_text()
    if "RINGKASAN EKSEKUTIF" in teks and "DAFTAR ISI" not in teks and i > 3:
        mulai = i
        break

peta = {}
for c in caps:
    kunci = re.sub(r"\s+", "", c)
    for i in range(mulai, len(halaman)):
        if kunci in halaman[i]:
            peta[c] = i + 1
            break
    else:
        pendek = kunci[:50]
        for i in range(mulai, len(halaman)):
            if pendek in halaman[i]:
                peta[c] = i + 1
                break

json.dump(peta, open(PETA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("caption:", len(caps), "| dapat halaman:", len(peta), "| halaman total:", pdf.page_count)
hilang = [c for c in caps if c not in peta]
print("belum ketemu:", hilang[:5])
