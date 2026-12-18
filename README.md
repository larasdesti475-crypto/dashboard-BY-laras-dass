# Dashboard DASS

Dashboard statis (HTML + JavaScript murni, tanpa library eksternal) untuk skor depresi, kecemasan, dan stres.
Data dibaca dari file CSV di repo ini, jadi dashboard otomatis ikut berubah saat datanya diperbarui.

> Data contoh bersifat simulasi, bukan data pasien nyata. Bukan alat diagnosis.

## Struktur

```
index.html                       dashboard
data/Sampel_Data_Kesehatan_Mental.xlsx   sumber data (Excel)
data/data_dass.csv               hasil konversi, dibaca dashboard
scripts/xlsx_to_csv.py           konversi Excel ke CSV
.github/workflows/pages.yml      otomatisasi konversi + deploy GitHub Pages
```

## Cara pasang di GitHub

1. Buat repo baru, unggah semua isi folder ini ke branch `main`.
2. Buka **Settings > Pages**, pada **Source** pilih **GitHub Actions**.
3. Buka tab **Actions**, jalankan workflow *Sinkron data & deploy dashboard* (atau cukup push sekali).
4. Dashboard tersedia di `https://USERNAME.github.io/NAMA-REPO/`.

## Cara memperbarui data

**Opsi A, lewat Excel (default).** Ganti file `.xlsx` di folder `data/` (sheet `Data_2000_Responden`, kolom sama)
lalu commit. Workflow mengubahnya menjadi `data/data_dass.csv` dan mendeploy ulang.

**Opsi B, langsung CSV.** Ganti `data/data_dass.csv` secara manual. Kolom wajib:
`responden_id, usia, jenis_kelamin, pendidikan, skor_depresi_0_27, kategori_skor_depresi,
skor_anxiety_0_21, kategori_skor_anxiety, skor_stres_0_40, kategori_skor_stres,
durasi_tidur_jam, dukungan_sosial_0_10`.

**Opsi C, Google Sheets.** Di Google Sheets: *File > Bagikan > Publikasikan ke web*, pilih sheet data dan format **CSV**,
salin URL-nya. Lalu di `index.html` ubah:

```js
const CONFIG = { DATA_URL: 'https://docs.google.com/spreadsheets/d/e/....../pub?output=csv' };
```

Perubahan di Google Sheets muncul di dashboard setelah halaman dimuat ulang (ada jeda cache beberapa menit dari Google).
Untuk mencoba cepat tanpa mengubah kode: `index.html?src=URL_CSV`.

**Opsi D, raw GitHub.** Set `DATA_URL` ke
`https://raw.githubusercontent.com/USERNAME/NAMA-REPO/main/data/data_dass.csv`
(berguna jika `index.html` di-host di tempat lain).

## Uji lokal

Browser memblokir `fetch` dari `file://`, jadi jalankan server kecil:

```bash
python -m http.server 8000
# buka http://localhost:8000
```

Atau buka `index.html` langsung lalu pakai tombol **Buka CSV lokal**.

## Catatan privasi

Jika nanti dipakai untuk data responden asli, jangan publikasikan repo atau Sheet secara publik.
Gunakan repo privat, hapus identitas responden, dan ikuti persetujuan etik penelitian.

## Analisis Tugas Besar (ML & XAI)

Analisis statistik dan machine learning untuk skrining stres Gen Z dan Milenial
ada di folder [`analisis-tubes/`](analisis-tubes/), berisi script Python, hasil olahan Excel,
grafik, dan laporan lengkap. Analisis ini memakai data yang sama dengan dashboard
(`data/data_dass.csv`).

