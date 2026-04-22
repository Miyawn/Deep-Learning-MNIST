# MNIST Recognition + Web Detector

Implementasi lengkap MNIST recognition (CNN) + aplikasi web untuk deteksi angka tulisan tangan.

## 0) Prasyarat penting (Windows)

- TensorFlow stabil umumnya belum mendukung Python 3.13.
- Gunakan Python 3.11 atau 3.12.
- Cek versi yang tersedia:

```powershell
py -0p
```

- Jika belum ada 3.11/3.12, install dulu dari python.org lalu pastikan muncul di `py -0p`.

## 1) Setup

```bash
cd mnist-web
py -3.12 -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Train model

```bash
python train.py --epochs 5
```

Model akan tersimpan di:

- `model/mnist_cnn.keras`

## 3) Jalankan web app

```bash
python app.py
```

Buka browser:

- `http://127.0.0.1:5000`

## 4) Cara pakai

- Gambar angka 0-9 di canvas hitam.
- Klik `Predict` untuk inferensi.
- Klik `Clear` untuk reset canvas.
- Panel kanan menunjukkan probabilitas setiap kelas (0-9).

## Model dalam bentuk Python

- Definisi arsitektur + helper inferensi ada di `mnist_model.py`.
- Contoh pakai:

```python
import numpy as np
from mnist_model import load_trained_model, predict_digit

model = load_trained_model("model/mnist_cnn.keras")
dummy = np.zeros((28, 28), dtype=np.float32)
pred, probs = predict_digit(model, dummy)
print(pred, probs)
```

## Catatan

- Preprocessing pada backend menyesuaikan format canvas menjadi grayscale 28x28 seperti MNIST.
- Jika ingin model lebih akurat, tambah epoch: `python train.py --epochs 10`.
- Jika command `py -3.12` gagal, berarti Python 3.12 belum terpasang.

## Assets gimmick CR7

- `static/ronaldo.jpg` diambil dari Wikimedia Commons (CC BY-SA 2.0):
  - https://commons.wikimedia.org/wiki/File:Cristiano_Ronaldo_(3).jpg
- `static/siuuu.wav` digenerate lokal dengan Windows `System.Speech` (TTS).
- Untuk suara yang lebih khas, tambahkan file `static/siuuu_real.mp3`.
  - App otomatis pakai `siuuu_real.mp3` jika ada, jika tidak akan fallback ke `siuuu.wav`.
- Saat prediksi `7`, audio diproses dengan efek stadium (echo + reverb) di browser.
