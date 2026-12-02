# TikTok Hand Tracking Effects

Aplikasi kamera real-time berbasis Python, OpenCV, dan MediaPipe Hand Landmarker yang menghasilkan efek visual interaktif bergaya filter TikTok pada 60 FPS secara asinkron.

## Fitur Utama

- **60 FPS Async Pipeline**: Pembacaan kamera (`AsyncCamera`) dan deteksi tangan (`AsyncHandTracker`) berjalan di thread terpisah agar animasi tetap mulus tanpa *stutter*.
- **Pelacakan 2 Tangan (21 Landmark/Tangan)**: Dilengkapi *velocity-adaptive smoothing* dan transisi efek *fade-in / fade-out*.
- **Gesture Otomatis**:
  - `THUMBS UP` / `POINTING` → **Golden Sparkles** (ledakan kilau & jejak komet).
  - `THUMBS DOWN` → **Extreme Thunderstorm** (hujan biru deras, percikan riak, & petir fraktal bercabang).
  - **Dua Tangan Membentuk Hati** → **Flying Love Stream** (aliran hati glowing 3D, cincin energi, & vignette neon pink).
  - `ROCK` (telunjuk & kelingking terangkat) → **Cyberpunk Laser Club** (bola disko, sinar laser gradien kontinu, busur listrik antar-tangan, grid lantai neon, & equalizer bar pelangi).
- **Mode Portrait (9:16) & Landscape (16:9)**: Ukuran jendela otomatis menyesuaikan resolusi layar laptop dengan rasio aspek terkunci (`WINDOW_KEEPRATIO`).
- **Auto-Download Model**: Model resmi `hand_landmarker.task` MediaPipe otomatis diunduh saat program pertama kali dijalankan.

## Kebutuhan Sistem

- Windows 10/11 64-bit (atau Linux/macOS dengan penyesuaian webcam)
- Python 3.9–3.14 (64-bit)
- Webcam
- Koneksi internet saat instalasi dependensi dan unduhan model pertama kali

## Instalasi & Menjalankan (Windows)

### Cara Cepat (Batch Script)

1. Clone atau ekstrak repositori ini:
   ```powershell
   git clone https://github.com/<username>/<repo-name>.git
   cd hand_tracking_tiktok
   ```
2. Klik dua kali `setup.bat` (membuat `.venv` dan menginstal `requirements.txt`).
3. Klik dua kali `run.bat` untuk menjalankan dalam mode portrait.

### Melalui Terminal (PowerShell)

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --orientation portrait
```

Untuk mode landscape:

```powershell
.\.venv\Scripts\python.exe main.py --orientation landscape
```

Jika kamera utama bukan index `0`:

```powershell
.\.venv\Scripts\python.exe main.py --camera 1 --orientation portrait
```

## Kontrol Keyboard

| Tombol | Fungsi |
|---|---|
| `0` | Mode otomatis mengikuti gesture tangan |
| `1` | Extreme Thunderstorm (hujan & petir) |
| `2` | Flying Love Stream (hati glowing) |
| `3` | Cyberpunk Laser Club (bola disko & laser) |
| `4` | Golden Sparkles |
| `5` | Kamera & rangka tangan saja |
| `M` | Mirror kamera aktif/nonaktif |
| `O` | Ganti tampilan Portrait / Landscape |
| `F` | Fullscreen aktif/nonaktif |
| `Q`, `Esc`, atau tombol `X` | Keluar dari program |

## Tips Agar Gesture Terbaca Akurat

- Gunakan pencahayaan cukup dan pastikan seluruh telapak hingga ujung jari terlihat di kamera.
- **`THUMBS UP`**: Arahkan jempol ke atas dan lipat keempat jari lainnya.
- **`THUMBS DOWN`**: Arahkan jempol ke bawah dengan keempat jari lainnya terlipat.
- **`ROCK`**: Angkat jari telunjuk dan kelingking, lipat jari tengah dan jari manis.
- **`HEART`**: Gunakan dua tangan; dekatkan ujung kedua telunjuk di bagian atas dan kedua ibu jari di bagian bawah membentuk hati.

## Struktur Proyek

```text
hand_tracking_tiktok/
├── main.py             # Aplikasi utama (async camera, hand tracking, & efek visual)
├── requirements.txt    # Daftar dependensi Python
├── setup.bat           # Skrip instalasi virtual environment Windows
├── run.bat             # Skrip peluncur cepat Windows
├── .gitignore          # Mengecualikan .venv, cache Python, dan file model unduhan
└── LICENSE             # Lisensi MIT
```

## Lisensi

Dirilis di bawah lisensi [MIT](LICENSE).
