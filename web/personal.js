// "Teach it your face": a small model of how you make each expression, built
// in the browser from your own blendshape changes (the same numbers the
// calibration measures). It is a nearest-average classifier: nothing is
// uploaded, no picture is kept, only a few lists of numbers.

import { FEATURE_KEYS } from "./face.js";
import { GESTURE_WEIGHT, NEUTRAL_SUPPRESSION, NEUTRAL_SUPPRESSION_THRESHOLD } from "./mood.js";

export const TEACH_STEPS = [
  { label: "neutral", text: "Relaxed face" },
  { label: "happy", text: "Big smile" },
  { label: "surprise", text: "Look shocked" },
  { label: "angry", text: "Look angry" },
  { label: "sad", text: "Look sad" },
];

export const PERSONAL_WEIGHT = 0.6;   // how much your model counts against the general one
export const MIN_SAMPLES = 8;
// An expression must move your face this much (average of the five signals that
// changed most) from your relaxed face, and this much from the others.
export const MIN_FROM_NEUTRAL = 0.1;
export const MIN_APART = 0.06;
const SPREAD_FLOOR = 0.04;
const UNSURE_DISTANCE = 8;

const vector = (deltas) => FEATURE_KEYS.map((k) => Number(deltas[k]) || 0);

const mean = (rows) => rows[0].map((_, i) => rows.reduce((s, r) => s + r[i], 0) / rows.length);

// How different two average faces are: the mean of the five biggest changes.
export function separation(a, b) {
  const top = a.map((v, i) => Math.abs(v - b[i])).sort((x, y) => y - x).slice(0, 5);
  return top.reduce((s, v) => s + v, 0) / top.length;
}

// samples: { label: [deltas, ...] }. Expressions that look like your relaxed
// face, or like one already learned, are left out and listed in rejected.
// model is null unless the relaxed face and at least one expression remain.
export function trainFaceModel(samples) {
  const rows = {};
  for (const { label } of TEACH_STEPS) {
    if ((samples[label] || []).length >= MIN_SAMPLES) rows[label] = samples[label].map(vector);
  }
  const rejected = [];
  if (!rows.neutral) return { model: null, rejected };
  const centers = { neutral: mean(rows.neutral) };
  for (const label of Object.keys(rows)) {
    if (label === "neutral") continue;
    const center = mean(rows[label]);
    const clash = Object.entries(centers).some(([other, c]) =>
      separation(center, c) < (other === "neutral" ? MIN_FROM_NEUTRAL : MIN_APART));
    if (clash) rejected.push(label);
    else centers[label] = center;
  }
  const labels = Object.keys(centers);
  if (labels.length < 2) return { model: null, rejected };
  // How much each signal normally wobbles while you hold an expression.
  const spread = FEATURE_KEYS.map((_, i) => {
    let sum = 0, n = 0;
    for (const label of labels) for (const r of rows[label]) { sum += (r[i] - centers[label][i]) ** 2; n += 1; }
    return Math.max(SPREAD_FLOOR, Math.sqrt(sum / n));
  });
  return { model: { version: 1, centers, spread }, rejected };
}

// Probabilities over the learned expressions for one frame, and how far to
// trust them: near 0 for a face unlike anything it learned.
export function predictFace(model, deltas) {
  const v = vector(deltas);
  const distances = Object.entries(model.centers).map(([label, c]) =>
    [label, v.reduce((s, x, i) => s + ((x - c[i]) / model.spread[i]) ** 2, 0) / v.length]);
  const nearest = Math.min(...distances.map(([, d]) => d));
  const scores = distances.map(([label, d]) => [label, Math.exp(-(d - nearest) * 3)]);
  const total = scores.reduce((s, [, x]) => s + x, 0);
  return {
    probs: Object.fromEntries(scores.map(([label, x]) => [label, x / total])),
    trust: 1 / (1 + (nearest / UNSURE_DISTANCE) ** 2),
  };
}

// Mixes your model into the moods read from your face, then adds the hand
// signs on top as mood.js does, so your model never weakens a gesture.
export function applyPersonal(faceMoods, prediction, gestureTags = {}) {
  const weight = PERSONAL_WEIGHT * prediction.trust;
  const out = { ...faceMoods };
  for (const [label, p] of Object.entries(prediction.probs)) out[label] = (1 - weight) * (out[label] || 0) + weight * p;
  let gesture = 0;
  for (const [tag, score] of Object.entries(gestureTags)) {
    out[tag] = (out[tag] || 0) + score * GESTURE_WEIGHT;
    gesture = Math.max(gesture, score * GESTURE_WEIGHT);
  }
  if ("neutral" in out && gesture > NEUTRAL_SUPPRESSION_THRESHOLD) out.neutral *= NEUTRAL_SUPPRESSION;
  return out;
}

// Saved data back to a model, or null if it is damaged or from another version.
export function readFaceModel(raw) {
  if (!raw || raw.version !== 1 || !raw.centers || typeof raw.centers !== "object") return null;
  const numbers = (a) => Array.isArray(a) && a.length === FEATURE_KEYS.length && a.every(Number.isFinite);
  const known = new Set(TEACH_STEPS.map((s) => s.label));
  const entries = Object.entries(raw.centers);
  if (entries.length < 2 || !raw.centers.neutral || !entries.every(([k, v]) => known.has(k) && numbers(v))) return null;
  if (!numbers(raw.spread) || raw.spread.some((s) => !(s > 0))) return null;
  return { version: 1, centers: raw.centers, spread: raw.spread };
}
