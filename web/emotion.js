// The 7-class emotion model from the desktop app, running in the browser
// through LiteRT.js. Same .tflite file, same 7 outputs, and the same way of
// preparing the face as vision.py: turned level, cut out around the face
// points, brightened when dim, and read twice, once mirrored. The browser and
// cv2 resize slightly differently, so single pixels can differ.

const LITERT_VERSION = "2.5.3";
// This site's own copy first (dev/vendor.sh), the public one if that fails.
// The package imports another one by name, which a browser cannot do, so both
// copies are builds with that import resolved.
const own = (path) => new URL(`./vendor/litert-${LITERT_VERSION}/${path}`, import.meta.url).href;
const PUBLIC_LITERT = `https://cdn.jsdelivr.net/npm/@litertjs/core@${LITERT_VERSION}`;
const LITERT_SOURCES = [
  { module: own("litert.js"), wasm: own("litert_wasm_compat_internal.js") },
  { module: `${PUBLIC_LITERT}/+esm`, wasm: `${PUBLIC_LITERT}/wasm/` },
];
const MODEL_URL = "./emotion_model_quantized.tflite";

export const EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"];

export const TARGET = 64;
// Below this spread between a face's dark and bright parts, contrast is
// restored. Ordinary light is left alone, where stretching it only hurts.
export const DIM_SPREAD = 120;
const RIGHT_EYE = 33;      // outer corners, in MediaPipe's face points
const LEFT_EYE = 263;

// Pure helpers, kept separate so they can be checked in Node without a browser.

// points: [[x, y], ...] in pixels. The square around the face once the head is
// turned level: its middle, half its side, and the head's tilt in radians.
export function facePose(points) {
  const angle = Math.atan2(points[LEFT_EYE][1] - points[RIGHT_EYE][1], points[LEFT_EYE][0] - points[RIGHT_EYE][0]);
  const c = Math.cos(angle), s = Math.sin(angle);
  let u0 = Infinity, u1 = -Infinity, v0 = Infinity, v1 = -Infinity;
  for (const [x, y] of points) {
    const u = c * x + s * y, v = -s * x + c * y;
    u0 = Math.min(u0, u); u1 = Math.max(u1, u);
    v0 = Math.min(v0, v); v1 = Math.max(v1, v);
  }
  const u = (u0 + u1) / 2, v = (v0 + v1) / 2;
  return { x: c * u - s * v, y: s * u + c * v, half: Math.max(u1 - u0, v1 - v0) / 2, angle };
}

// Frame pixels -> the model's TARGET x TARGET square, as canvas setTransform
// arguments [a, b, c, d, e, f].
export function poseTransform({ x, y, half, angle }) {
  const k = TARGET / 2 / half;
  const c = Math.cos(angle) * k, s = Math.sin(angle) * k;
  return [c, -s, s, c, TARGET / 2 - c * x - s * y, TARGET / 2 + s * x - c * y];
}

// Dark and bright ends of the face, leaving out the outer 1% on each side.
export function grayRange(gray) {
  const counts = new Array(256).fill(0);
  for (const g of gray) counts[g] += 1;
  const at = (share) => {
    let seen = 0;
    for (let g = 0; g < 256; g++) {
      seen += counts[g];
      if (seen >= share * gray.length) return g;
    }
    return 255;
  };
  return [at(0.01), at(0.99)];
}

// Gray face -> model input in [-1, 1], with contrast restored if it is dim.
export function toModelInput(gray) {
  const [lo, hi] = grayRange(gray);
  const dim = hi - lo < DIM_SPREAD;
  const gain = 255 / Math.max(hi - lo, 20);
  const out = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i++) {
    out[i] = normalize(dim ? Math.min(255, Math.max(0, (gray[i] - lo) * gain)) : gray[i]);
  }
  return out;
}

export function mirrored(input) {
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i++) out[i] = input[i - 2 * (i % TARGET) + TARGET - 1];
  return out;
}

// cv2.COLOR_BGR2GRAY, reproduced exactly. OpenCV does this in fixed point
// with the 0.299 / 0.587 / 0.114 weights scaled by 2^15, summed as integers,
// then rounded by adding half and shifting. Checked against cv2 on all 16.7
// million possible pixels (OpenCV 4.11 and 4.14 on x86).
export function grayOf(r, g, b) {
  return (r * 9798 + g * 19235 + b * 3735 + 16384) >> 15;
}

// (pixel / 255 - 0.5) * 2, the model's expected [-1, 1] range.
export function normalize(gray) {
  return (gray / 255.0 - 0.5) * 2.0;
}

// Mean gray value of an rgba buffer, rounded the way cv2 stores a float
// border value into an 8-bit image.
export function meanGray(rgba) {
  let sum = 0;
  const n = rgba.length / 4;
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    sum += grayOf(rgba[o], rgba[o + 1], rgba[o + 2]);
  }
  return n ? Math.round(sum / n) : 128;
}

export class EmotionDetector {
  constructor() {
    this.model = null;
    this.ready = false;
    this.failed = false;
    this.loading = null;
    this.canvas = null;
    this.ctx = null;
    this.rowCanvas = null;
    this.rowCtx = null;
    this.Tensor = null;
  }

  // Safe to call more than once; later calls share the first load.
  load() {
    if (!this.loading) this.loading = this._load();
    return this.loading;
  }

  async _loadRuntime() {
    let lastErr = null;
    for (const source of LITERT_SOURCES) {
      try {
        const lib = await import(source.module);
        await lib.loadLiteRt(source.wasm);
        return lib;
      } catch (err) {
        lastErr = err;
        console.warn("emotion runtime did not load, trying the next copy:", err && err.message ? err.message : err);
      }
    }
    throw lastErr;
  }

  async _load() {
    try {
      const lib = await this._loadRuntime();
      this.model = await lib.loadAndCompile(MODEL_URL, { accelerator: "wasm" });
      this.Tensor = lib.Tensor;

      const inputs = this.model.getInputDetails ? this.model.getInputDetails() : null;
      if (inputs && inputs[0] && inputs[0].shape) {
        const s = Array.from(inputs[0].shape).join("x");
        if (s !== `1x${TARGET}x${TARGET}x1`) throw new Error(`unexpected model input shape ${s}`);
      }

      this.canvas = document.createElement("canvas");
      this.canvas.width = TARGET;
      this.canvas.height = TARGET;
      this.ctx = this.canvas.getContext("2d", { willReadFrequently: true });
      this.rowCanvas = document.createElement("canvas");
      this.rowCtx = this.rowCanvas.getContext("2d", { willReadFrequently: true });
      this.ready = true;
    } catch (err) {
      this.failed = true;
      console.warn("emotion model unavailable, continuing on face signals only:", err && err.message ? err.message : err);
    }
  }

  // vision.py pads the frame with the mean gray of its bottom two rows.
  _padValue(video, vw, vh) {
    if (this.rowCanvas.width !== vw) this.rowCanvas.width = vw;
    if (this.rowCanvas.height !== 2) this.rowCanvas.height = 2;
    this.rowCtx.drawImage(video, 0, vh - 2, vw, 2, 0, 0, vw, 2);
    return meanGray(this.rowCtx.getImageData(0, 0, vw, 2).data);
  }

  // Returns {label: score} for the 7 classes, or null if not ready / no face.
  async detect(video, landmarks) {
    if (!this.ready || !landmarks || !landmarks.length) return null;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return null;

    const pose = facePose(landmarks.map((p) => [p.x * vw, p.y * vh]));
    if (!(pose.half > 1)) return null;

    // The pixel data is never mirrored; only the on-screen video is, in CSS.
    const ctx = this.ctx;
    const pad = this._padValue(video, vw, vh);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = `rgb(${pad},${pad},${pad})`;
    ctx.fillRect(0, 0, TARGET, TARGET);
    ctx.imageSmoothingQuality = "high";
    ctx.setTransform(...poseTransform(pose));
    ctx.drawImage(video, 0, 0, vw, vh);

    const rgba = ctx.getImageData(0, 0, TARGET, TARGET).data;
    const gray = new Uint8Array(TARGET * TARGET);
    for (let i = 0; i < gray.length; i++) gray[i] = grayOf(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]);
    const input = toModelInput(gray);
    try {
      const straight = await this._run(input);
      const flipped = await this._run(mirrored(input));
      return Object.fromEntries(EMOTION_LABELS.map((label, i) => [label, (straight[i] + flipped[i]) / 2]));
    } catch (err) {
      console.warn("emotion inference skipped:", err && err.message ? err.message : err);
      return null;
    }
  }

  async _run(input) {
    let tensor = null, outputs = null;
    try {
      tensor = new this.Tensor(input, [1, TARGET, TARGET, 1]);
      outputs = await this.model.run(tensor);
      const out = Array.isArray(outputs) ? outputs[0] : outputs;
      return Array.from(await out.data());
    } finally {
      try { tensor && tensor.delete && tensor.delete(); } catch (_) {}
      try {
        const arr = Array.isArray(outputs) ? outputs : outputs ? [outputs] : [];
        for (const o of arr) o.delete && o.delete();
      } catch (_) {}
    }
  }
}
