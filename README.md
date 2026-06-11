# Smart Rice Quality Analyzer 🌾

Aplikasi analisis kualitas beras berbasis desktop menggunakan Python, OpenCV, dan Tkinter. Aplikasi ini mendeteksi jumlah butir beras secara otomatis, memisahkan butir yang berhimpitan/menempel (menggunakan **Local Maxima Watershed**), serta mengklasifikasikan butir bersih vs kotor berdasarkan rentang warna HSV.

## ✨ Fitur Utama

- **Segmentasi Latar Belakang Adaptif**: Secara otomatis memilih metode Otsu standard atau inverted berdasarkan kondisi kontras latar belakang gambar (terang vs gelap).
- **Pemisahan Butir Menumpuk**: Implementasi **Local Maxima Distance-Transform Watershed** untuk mendeteksi gundukan beras secara individual dengan akurasi tinggi.
- **Deteksi Impurities (Butir Kotor)**: Menggunakan analisis rentang warna HSV untuk mendeteksi kotoran, batu, sekam padi, maupun butir kuning/kusam.
- **Pengaturan Pipeline Interaktif**: Panel kontrol interaktif untuk mengaktifkan/menonaktifkan langkah pemrosesan citra secara *live* (Gaussian Blur, CLAHE, Morfologi, Watershed).
- **Ekspor Laporan**:
  - Simpan visualisasi hasil analisis sebagai gambar PNG/JPG.
  - Ekspor metrik detail per butir beras (luas px, aspect ratio) ke file **CSV**.

## 🚀 Persyaratan Sistem

Pastikan Anda telah menginstal pustaka berikut sebelum menjalankan aplikasi:

```bash
pip install opencv-python numpy pillow
```

## 💻 Cara Menjalankan

Jalankan skrip utama menggunakan Python:

```bash
python rice_analyzer.py
```

## 📌 Panduan Pengambilan Foto

Untuk hasil akurasi terbaik:
1. Letakkan beras di atas alas putih/terang dengan cahaya merata.
2. Hindari bayangan tajam di atas area objek beras.
3. Ambil foto secara lurus dari arah atas (*top-down*).
