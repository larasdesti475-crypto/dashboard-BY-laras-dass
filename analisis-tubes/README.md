# Evaluasi Statistik Model Machine Learning dan Explainable AI untuk Skrining Tingkat Stres pada Generasi Z dan Milenial

Tugas Besar Pra-UAS — **Statistics for Computer Science (MCS 103)**
Magister Ilmu Komputer, Universitas Esa Unggul Jakarta, 2026

**Laras Destiani** — NIM 20260804008
Dosen: Munawar, S.TP, M.Msi, Ph.D

> ⚠️ **Data sintetik (simulasi), bukan data pasien nyata.** Model dalam repositori ini hanya untuk latihan metodologi dan **bukan alat diagnosis**.

## Ringkasan

Proyek ini menguji enam temuan awal dari Systematic Literature Review (SLR) *"Machine Learning dan Explainable AI untuk Skrining Tingkat Stres pada Generasi Z dan Milenial"* dengan data sintetik 2.000 responden (1.941 responden setelah difilter ke usia 18–45).

- **Target:** stres tinggi (PSS-10 ≥ 27) vs bukan stres tinggi. Prevalensi 28,3% (CI 95%: 26,3%–30,3%).
- **Fitur Set A:** durasi tidur, dukungan sosial, usia, jenis kelamin, pendidikan.
- **Fitur Set B:** Set A + skor depresi (PHQ-9) dan kecemasan (GAD-7).
- **Model:** Dummy, aturan (forward chaining), Logistic Regression, Random Forest, SVM, Neural Network (MLP).
- **Evaluasi:** 10-fold CV diulang 3 kali, hold-out 20%, uji Friedman, Wilcoxon, McNemar.
- **XAI:** SHAP dan permutation importance.

### Temuan utama

| Temuan SLR | Status |
|---|---|
| T1 Performa ditentukan data dan fitur | Sejalan (AUC naik dari ±0,63 ke ±0,80 dengan Set B) |
| T2 SVM, RF, NN menjanjikan | Sejalan sebagian (Logistic Regression justru terbaik) |
| T3 ML tidak otomatis unggul dari aturan | Sejalan |
| T4 Akurasi saja tidak cukup | Sejalan |
| T5 Generalisasi merupakan tantangan | Tidak sejalan (performa stabil lintas generasi) |
| T6 XAI membantu pemahaman, bukan bukti kebenaran | Sejalan |

## Data

Data mentah (2.000 baris, 13 kolom) memakai file yang sama dengan dashboard: [`../data/data_dass.csv`](../data/data_dass.csv).

## Struktur folder

```
analisis-tubes/
├── analisis_skrining_stres.py   # script analisis lengkap
├── requirements.txt             # daftar library Python
├── output/                      # hasil olahan (dibuat ulang saat script dijalankan)
│   ├── data_bersih.csv
│   ├── hasil_olahan_skrining_stres.xlsx
│   ├── skor_cv_per_fold.csv
│   ├── prediksi_holdout.csv
│   ├── angka_kunci.csv
│   └── gambar/                  # grafik g1–g9
└── laporan/
    └── Laras_Destiani_..._Laporan_....docx
```

## Cara menjalankan

```bash
cd analisis-tubes
pip install -r requirements.txt
python analisis_skrining_stres.py ../data/data_dass.csv
```

Tanpa argumen, script membaca data langsung dari Google Sheets (perlu internet):

```bash
python analisis_skrining_stres.py
```

Seed acak ditetapkan (42), sehingga hasil di folder `output/` sama dengan angka di laporan.

## Alur analisis

1. Load & cleaning data
2. Statistik deskriptif & EDA
3. Interval kepercayaan & ukuran sampel
4. Uji fitur: Mann-Whitney, Chi-square, Spearman
5. Regresi logistik (odds ratio)
6. Baseline aturan vs ML (CV, Friedman, Wilcoxon, McNemar)
7. Generalisasi lintas generasi
8. Explainable AI (SHAP, permutation importance)
9. Visualisasi
10. Simpan data olahan
