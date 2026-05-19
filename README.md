# Klasifikasi Genre Lagu

Aplikasi klasifikasi genre musik berbasis **Streamlit** dan **PyTorch EfficientNet-B2**. Project ini mengubah file audio menjadi mel-spectrogram, lalu memprediksi genre musik menggunakan model deep learning yang sudah dilatih.

## Fitur

- Upload file audio berformat `.wav` atau `.mp3`
- Konversi audio menjadi mel-spectrogram
- Prediksi 10 genre musik:
  - Blues
  - Classical
  - Country
  - Disco
  - Hiphop
  - Jazz
  - Metal
  - Pop
  - Reggae
  - Rock
- Menampilkan confidence score dan probabilitas seluruh genre
- Visualisasi spectrogram dari audio yang diunggah

## Struktur Project

```text
.
├── app.py                    # Aplikasi Streamlit utama
├── app2.py                   # Versi aplikasi yang mengambil potongan audio dari bagian tengah lagu
├── convert.py                # Script konversi dataset audio menjadi gambar spectrogram
├── train.ipynb               # Notebook training model
├── models/
│   ├── hasil.pth             # Model utama yang digunakan aplikasi
│   ├── hasil40.pth
│   └── hasil100.pth
├── outputs/
│   ├── efficientnet_b2_best.pth
│   └── label_map.txt
└── results/
    ├── confusion_matrix.png
    └── training_history.png
```

## Teknologi yang Digunakan

- Python
- Streamlit
- PyTorch
- Torchvision
- Librosa
- Matplotlib
- NumPy
- Pillow

## Instalasi

1. Clone repository:

```bash
git clone https://github.com/USERNAME/NAMA-REPOSITORY.git
cd NAMA-REPOSITORY
```

2. Buat virtual environment:

```bash
python -m venv .venv
```

3. Aktifkan virtual environment.

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

4. Install dependency:

```bash
pip install streamlit torch torchvision librosa matplotlib numpy pillow tqdm
```

## Cara Menjalankan Aplikasi

Jalankan aplikasi Streamlit:

```bash
streamlit run app.py
```

Atau jalankan versi lain yang menganalisis bagian tengah lagu:

```bash
streamlit run app2.py
```

Setelah aplikasi terbuka di browser, upload file audio `.wav` atau `.mp3`, lalu aplikasi akan menampilkan spectrogram dan hasil prediksi genre.

## Cara Kerja Singkat

1. File audio diunggah melalui Streamlit.
2. Audio dibaca menggunakan Librosa dengan sample rate 22050 Hz.
3. Audio dikonversi menjadi mel-spectrogram.
4. Spectrogram diubah menjadi gambar RGB dan di-resize ke 224x224 piksel.
5. Gambar dimasukkan ke model EfficientNet-B2.
6. Aplikasi menampilkan genre dengan probabilitas tertinggi beserta confidence score.

## Konversi Dataset Audio

Script [convert.py](convert.py) digunakan untuk mengubah dataset audio menjadi gambar mel-spectrogram. Sesuaikan nilai `AUDIO_DIR` dan `OUTPUT_DIR` di dalam file tersebut sebelum menjalankan:

```bash
python convert.py
```

## Hasil Training

Project menyertakan visualisasi hasil training di folder [results](results/):

- [training_history.png](results/training_history.png)
- [confusion_matrix.png](results/confusion_matrix.png)

## Catatan Model

Aplikasi utama menggunakan model:

```text
models/hasil.pth
```

Pastikan file model tersebut tersedia sebelum menjalankan aplikasi.

## Anggota Kelompok

Kelompok 4:

1. Hisyam Fadhila Rahman
2. Arif Efendi
3. Muhammad Irfan Aprianto
4. Rionaldi Nugroho
5. Alfian Indra Jaya

## Lisensi

Project ini dibuat untuk keperluan pembelajaran/UAS Kecerdasan Buatan.
