"""Ubah sheet data Excel menjadi data/data_dass.csv.
Pemakaian: python scripts/xlsx_to_csv.py [file.xlsx] [nama_sheet]
"""
import sys, glob
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else (glob.glob("data/*.xlsx") or [None])[0]
sheet = sys.argv[2] if len(sys.argv) > 2 else "Data_2000_Responden"
if not src:
    sys.exit("Tidak ada file .xlsx di folder data/")

df = pd.read_excel(src, sheet_name=sheet)
need = ["responden_id","usia","jenis_kelamin","pendidikan","skor_depresi_0_27","kategori_skor_depresi",
        "skor_anxiety_0_21","kategori_skor_anxiety","skor_stres_0_40","kategori_skor_stres",
        "durasi_tidur_jam","dukungan_sosial_0_10"]
missing = [c for c in need if c not in df.columns]
if missing:
    sys.exit(f"Kolom hilang: {missing}")
df.to_csv("data/data_dass.csv", index=False, encoding="utf-8")
print(f"OK: {len(df)} baris -> data/data_dass.csv")
