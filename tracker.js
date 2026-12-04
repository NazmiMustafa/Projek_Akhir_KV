/**
 * MultiObjectTracker
 * ------------------
 * Algoritma Multi-Object Tracking berbasis kombinasi IoU (Intersection over Union)
 * dan Centroid Distance untuk menjaga konsistensi Tracking ID antar frame,
 * menyimpan riwayat koordinat centroid (motion trail), dan menghitung
 * perlintasan garis virtual (Virtual Line Crossing Counter).
 */
class MultiObjectTracker {
  /**
   * @param {Object} options
   * @param {number} [options.iouThreshold=0.25] Ambang batas minimum IoU untuk kecocokan
   * @param {number} [options.maxCentroidDistance=110] Jarak maksimum centroid (piksel)
   * @param {number} [options.maxMissedFrames=15] Maksimal frame hilang sebelum track dihapus
   * @param {number} [options.maxTrailLength=25] Panjang maksimal titik riwayat motion trail
   * @param {number} [options.lineRatio=0.5] Posisi garis virtual horizontal (0.0 - 1.0)
   */
  constructor(options = {}) {
    this.iouThreshold = options.iouThreshold ?? 0.25;
    this.maxCentroidDistance = options.maxCentroidDistance ?? 110;
    this.maxMissedFrames = options.maxMissedFrames ?? 15;
    this.maxTrailLength = options.maxTrailLength ?? 25;
    this.lineRatio = options.lineRatio ?? 0.5;

    this.nextId = 1;
    this.tracks = new Map(); // trackId -> TrackObject
    this.inCount = 0;
    this.outCount = 0;
  }

  /**
   * Reset seluruh state tracker, counter, dan riwayat ID.
   */
  reset() {
    this.nextId = 1;
    this.tracks.clear();
    this.inCount = 0;
    this.outCount = 0;
  }

  /**
   * Menghitung titik tengah (centroid) dari bounding box [x, y, width, height].
   * @param {number[]} bbox
   * @returns {{ x: number, y: number }}
   */
  static computeCentroid(bbox) {
    const [x, y, w, h] = bbox;
    return {
      x: x + w / 2,
      y: y + h / 2,
    };
  }

  /**
   * Menghitung Euclidean distance antara dua titik centroid.
   * @param {{ x: number, y: number }} a
   * @param {{ x: number, y: number }} b
   * @returns {number}
   */
  static computeDistance(a, b) {
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    return Math.hypot(dx, dy);
  }

  /**
   * Menghitung Intersection over Union (IoU) antara dua bounding box [x, y, w, h].
   * @param {number[]} boxA
   * @param {number[]} boxB
   * @returns {number} Nilai IoU antara 0.0 hingga 1.0
   */
  static computeIoU(boxA, boxB) {
    const [ax, ay, aw, ah] = boxA;
    const [bx, by, bw, bh] = boxB;

    const x1 = Math.max(ax, bx);
    const y1 = Math.max(ay, by);
    const x2 = Math.min(ax + aw, bx + bw);
    const y2 = Math.min(ay + ah, by + bh);

    const interW = Math.max(0, x2 - x1);
    const interH = Math.max(0, y2 - y1);
    const interArea = interW * interH;

    if (interArea <= 0) return 0;

    const areaA = aw * ah;
    const areaB = bw * bh;
    const unionArea = areaA + areaB - interArea;

    return unionArea > 0 ? interArea / unionArea : 0;
  }

  /**
   * Memperbarui tracker dengan daftar deteksi baru pada frame saat ini.
   *
   * @param {Array<{ bbox: number[], class: string, score: number }>} detections
   * @param {number} frameWidth Lebar frame asli dalam piksel
   * @param {number} frameHeight Tinggi frame asli dalam piksel
   * @returns {{ tracks: Array, crossingEvents: Array }}
   */
  update(detections, frameWidth, frameHeight) {
    const lineY = frameHeight * this.lineRatio;
    const crossingEvents = [];

    // Skala jarak maksimum centroid secara proporsional terhadap ukuran frame
    const adaptiveMaxDist = Math.max(
      this.maxCentroidDistance,
      Math.hypot(frameWidth, frameHeight) * 0.12
    );

    // Siapkan data deteksi beserta centroid-nya
    const detItems = detections.map((det, idx) => ({
      idx,
      bbox: det.bbox,
      class: det.class,
      score: det.score,
      centroid: MultiObjectTracker.computeCentroid(det.bbox),
    }));

    const activeTrackIds = Array.from(this.tracks.keys());
    const matchedTrackIds = new Set();
    const matchedDetIndices = new Set();

    // Bangun kandidat pasangan (track, detection) berdasarkan IoU + Centroid Distance
    const candidates = [];
    for (const trackId of activeTrackIds) {
      const track = this.tracks.get(trackId);
      for (const det of detItems) {
        // Utamakan kelas objek yang sama agar ID tidak tertukar antar jenis objek
        if (track.class !== det.class) continue;

        const iou = MultiObjectTracker.computeIoU(track.bbox, det.bbox);
        const dist = MultiObjectTracker.computeDistance(track.centroid, det.centroid);

        if (iou >= this.iouThreshold || dist <= adaptiveMaxDist) {
          const normDistScore = Math.max(0, 1 - dist / adaptiveMaxDist);
          const combinedScore = iou * 0.65 + normDistScore * 0.35;
          candidates.push({ trackId, detIdx: det.idx, score: combinedScore });
        }
      }
    }

    // Urutkan kandidat dari skor kecocokan tertinggi (greedy optimal assignment)
    candidates.sort((a, b) => b.score - a.score);

    for (const cand of candidates) {
      if (matchedTrackIds.has(cand.trackId) || matchedDetIndices.has(cand.detIdx)) {
        continue;
      }

      matchedTrackIds.add(cand.trackId);
      matchedDetIndices.add(cand.detIdx);

      const track = this.tracks.get(cand.trackId);
      const det = detItems[cand.detIdx];
      const prevSide = track.lastSide;
      const currSide = det.centroid.y < lineY ? 'above' : 'below';

      // Perbarui properti track
      track.bbox = det.bbox;
      track.score = det.score;
      track.centroid = det.centroid;
      track.missedFrames = 0;

      // Simpan riwayat centroid untuk motion trail
      track.trail.push({ x: det.centroid.x, y: det.centroid.y });
      if (track.trail.length > this.maxTrailLength) {
        track.trail.shift();
      }

      // Cek perlintasan garis virtual hanya jika ID ini belum pernah dihitung
      if (!track.hasCounted && prevSide !== currSide) {
        if (prevSide === 'above' && currSide === 'below') {
          this.inCount += 1;
          track.hasCounted = true;
          track.countedDirection = 'IN';
          crossingEvents.push({
            id: track.id,
            class: track.class,
            score: track.score,
            direction: 'IN',
            bbox: track.bbox,
          });
        } else if (prevSide === 'below' && currSide === 'above') {
          this.outCount += 1;
          track.hasCounted = true;
          track.countedDirection = 'OUT';
          crossingEvents.push({
            id: track.id,
            class: track.class,
            score: track.score,
            direction: 'OUT',
            bbox: track.bbox,
          });
        }
      }

      track.lastSide = currSide;
    }

    // Tangani track yang tidak terdeteksi di frame ini
    for (const trackId of activeTrackIds) {
      if (!matchedTrackIds.has(trackId)) {
        const track = this.tracks.get(trackId);
        track.missedFrames += 1;
        if (track.missedFrames > this.maxMissedFrames) {
          this.tracks.delete(trackId);
        }
      }
    }

    // Buat track baru untuk deteksi yang belum memiliki pasangan
    for (const det of detItems) {
      if (matchedDetIndices.has(det.idx)) continue;

      const id = this.nextId++;
      const initialSide = det.centroid.y < lineY ? 'above' : 'below';

      this.tracks.set(id, {
        id,
        class: det.class,
        score: det.score,
        bbox: det.bbox,
        centroid: det.centroid,
        trail: [{ x: det.centroid.x, y: det.centroid.y }],
        missedFrames: 0,
        lastSide: initialSide,
        hasCounted: false,
        countedDirection: null,
      });
    }

    // Kembalikan hanya track yang aktif terdeteksi pada frame ini (missedFrames === 0)
    const visibleTracks = Array.from(this.tracks.values()).filter(
      (t) => t.missedFrames === 0
    );

    return {
      tracks: visibleTracks,
      crossingEvents,
    };
  }
}

// Ekspos ke global scope agar kompatibel dengan script tag biasa (localhost, file://, GitHub Pages)
window.MultiObjectTracker = MultiObjectTracker;
