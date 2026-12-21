<h1 align="center">👁️ VisionTrack</h1>

<p align="center">
  <b>Real-Time Object Detection, Tracking & Line Crossing</b><br>
  Aplikasi web 100% client-side, tanpa backend server
</p>

<p align="center">
  <img src="https://img.shields.io/badge/TensorFlow.js-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow.js">
  <img src="https://img.shields.io/badge/Model-COCO--SSD-1E88E5" alt="COCO-SSD">
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black" alt="JavaScript">
  <img src="https://img.shields.io/badge/GitHub%20Pages-222222?logo=githubpages&logoColor=white" alt="GitHub Pages">
</p>

<p align="center">
  <a href="https://nazmimustafa.github.io/Projek_Akhir_KV/"><b>🌐 Buka Website</b></a> ·
  <a href="https://github.com/NazmiMustafa/Projek_Akhir_KV"><b>💻 Source Code</b></a>
</p>

---

## ✨ Fitur

- 🎯 **Deteksi objek real-time** dengan TensorFlow.js dan COCO-SSD.
- 🔁 **Multi-object tracking** dengan IoU, jarak centroid, dan jejak gerak.
- 🚧 **Penghitung garis virtual** (line crossing).
- 🎥 **3 mode input**.
- 📤 **Export** hasil ke CSV dan PNG.
- 🎨 **Tampilan modern** bertema putih, biru, dan cream.

## 🗂️ Struktur File

```text
├── index.html   # Struktur utama, UI workspace, dan CDN (TF.js, COCO-SSD)
├── style.css    # Desain UI dan overlay canvas responsif
├── tracker.js   # MultiObjectTracker (IoU, centroid, motion trail, line crossing)
├── app.js       # Mode input, inferensi, rendering canvas, export CSV & PNG
└── README.md    # Panduan lokal dan deploy
```

## 🚀 Menjalankan di Localhost

> Webcam hanya bisa diakses lewat `https://` atau `http://localhost`, jadi jangan membuka `index.html` langsung (`file://`).

**Opsi 1: VS Code Live Server.** Pasang ekstensi **Live Server** (Ritwick Dey), klik kanan `index.html`, lalu pilih **Open with Live Server**.

**Opsi 2: Python**

```powershell
python -m http.server 8000
```

Lalu buka `http://localhost:8000`.

**Opsi 3: Node.js**

```powershell
npx serve .
```

## ☁️ Hosting di GitHub Pages

Proyek ini sudah dilengkapi `.nojekyll` dan workflow [deploy-pages.yml](.github/workflows/deploy-pages.yml).

1. Push perubahan:

   ```powershell
   git add .
   git commit -m "Setup GitHub Pages deployment"
   git push origin main
   ```

2. Buka **Settings → Pages**.
3. Di **Build and deployment → Source**, pilih salah satu:
   - **GitHub Actions** (disarankan): deploy otomatis setiap push ke `main`.
   - **Deploy from a branch**: branch `main`, folder `/ (root)`, lalu **Save**.
4. Setelah selesai, buka https://nazmimustafa.github.io/Projek_Akhir_KV/
