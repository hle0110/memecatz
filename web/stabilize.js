// Keeps the camera picture steady: a gentle zoom that follows the face, with
// shake filtered out. It only moves what you see (a CSS transform); detection
// always reads the full camera frame.

// One Euro filter: heavy smoothing while the value is still, less when it
// moves fast, so jitter disappears without the picture lagging behind.
export class OneEuro {
  constructor({ minCutoff = 0.6, beta = 1.5, dCutoff = 1.0 } = {}) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.reset();
  }

  reset() { this.x = null; this.dx = 0; }

  filter(value, dt) {
    if (this.x === null || !(dt > 0)) {
      if (this.x === null) this.x = value;
      return this.x;
    }
    const alpha = (cutoff) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
    this.dx += alpha(this.dCutoff) * ((value - this.x) / dt - this.dx);
    this.x += alpha(this.minCutoff + this.beta * Math.abs(this.dx)) * (value - this.x);
    return this.x;
  }
}

export const MIN_ZOOM = 1.1;
export const MAX_ZOOM = 1.35;
const FACE_HEIGHT_TARGET = 0.5;     // of the picture's height

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// Landmarks (0..1 of the camera frame) -> center and height of the face.
export function faceBox(landmarks) {
  let minX = 1, minY = 1, maxX = 0, maxY = 0;
  for (const p of landmarks) {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  }
  return { cx: (minX + maxX) / 2, cy: (minY + maxY) / 2, h: maxY - minY };
}

export class Stabilizer {
  constructor() {
    this.cx = new OneEuro();
    this.cy = new OneEuro();
    this.zoom = new OneEuro({ minCutoff: 0.3, beta: 0.2 });
  }

  reset() { this.cx.reset(); this.cy.reset(); this.zoom.reset(); }

  // box: faceBox() or null when no face. videoAspect and viewAspect are
  // width / height; the video fills the view like object-fit: cover, mirrored.
  // wide: true eases out to the whole picture (hands in view).
  // Returns { scale, x, y }; x and y are shares of the view's width and height.
  update(box, dt, videoAspect, viewAspect, wide = false) {
    const scale = this.zoom.filter(wide || !box ? 1 : clamp(FACE_HEIGHT_TARGET / box.h, MIN_ZOOM, MAX_ZOOM), dt);
    const cx = this.cx.filter(box && !wide ? box.cx : 0.5, dt);
    const cy = this.cy.filter(box && !wide ? box.cy : 0.5, dt);
    const spreadX = Math.max(1, videoAspect / viewAspect);
    const spreadY = Math.max(1, viewAspect / videoAspect);
    // Never move so far that an edge of the picture comes into view.
    const room = Math.max(0, (scale - 1) / 2);
    return {
      scale,
      x: clamp(-(0.5 - cx) * spreadX * scale, -room, room),
      y: clamp(-(cy - 0.5) * spreadY * scale, -room, room),
    };
  }
}
