# VisionTrack — Real-Time Object Detection, Tracking & Line Crossing

Aplikasi web statis **100% client-side** (tanpa backend server) untuk **Real-Time Object Detection**, **Multi-Object Tracking**, dan **Virtual Line Crossing Counter** menggunakan **TensorFlow.js** dan model **COCO-SSD**. Dirancang dengan tampilan modern bertema **Putih, Biru, dan Cream** serta siap pakai di **localhost** maupun **GitHub Pages**.

---

## Struktur File

```text
├── index.html   # Struktur utama HTML5, UI workspace, & CDN (TF.js, COCO-SSD)
├── style.css    # Desain UI modern (Putih, Biru, Cream) & overlay canvas responsif
├── tracker.js   # Modul MultiObjectTracker (IoU, Centroid Distance, Motion Trail, Line Crossing)
├── app.js       # Kontrol 3 mode input, inferensi TF.js, rendering canvas, Export CSV & PNG
└── README.md    # Panduan menjalankan di localhost dan deploy ke GitHub Pages
```

---

## Cara Menjalankan di Localhost

> **Catatan:** Fitur akses webcam (`getUserMedia`) pada browser modern memerlukan konteks aman (`https://` atau `http://localhost`). Disarankan menjalankan aplikasi melalui local web server daripada membuka `index.html` secara langsung (`file://`).

### Opsi 1: VS Code Live Server
1. Buka folder proyek di **Visual Studio Code**.
2. Pasang ekstensi **Live Server** (by Ritwick Dey).
3. Klik kanan pada `index.html` → pilih **Open with Live Server**.

### Opsi 2: Python HTTP Server
```powershell
python -m http.server 8000
```
Lalu buka `http://localhost:8000` di browser.

### Opsi 3: Node.js (`npx serve`)
```powershell
npx serve .
```
