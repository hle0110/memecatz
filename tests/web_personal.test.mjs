// Run with: node --test tests/web_personal.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { trainFaceModel, predictFace, applyPersonal, readFaceModel, TEACH_STEPS, MIN_SAMPLES } from "../web/personal.js";

// Repeatable jitter, so a run never fails by chance.
let seed = 7;
const noise = () => ((seed = (seed * 48271) % 2147483647) / 2147483647 - 0.5) * 0.04;
const FACES = {
  neutral: {},
  happy: { mouthSmileLeft: 0.5, mouthSmileRight: 0.5, cheekSquintLeft: 0.3, cheekSquintRight: 0.3, mouthDimpleLeft: 0.2 },
  surprise: { jawOpen: 0.6, browInnerUp: 0.4, eyeWideLeft: 0.3, eyeWideRight: 0.3, browOuterUpLeft: 0.3 },
  angry: { browDownLeft: 0.5, browDownRight: 0.5, noseSneerLeft: 0.2, noseSneerRight: 0.2, mouthPressLeft: 0.2 },
  sad: { mouthFrownLeft: 0.3, mouthFrownRight: 0.3, browInnerUp: 0.25, mouthShrugLower: 0.2, mouthPucker: 0.15 },
};
const frames = (face, strength = 1, n = 30) => Array.from({ length: n }, () => {
  const out = {};
  for (const [k, v] of Object.entries(face)) out[k] = v * strength + noise();
  return out;
});
const all = () => Object.fromEntries(TEACH_STEPS.map(({ label }) => [label, frames(FACES[label])]));
const best = (p) => Object.entries(p.probs).sort((a, b) => b[1] - a[1])[0][0];

test("learned expressions are recognised, also when made a bit weaker", () => {
  const { model, rejected } = trainFaceModel(all());
  assert.deepEqual(rejected, []);
  for (const { label } of TEACH_STEPS) {
    for (const strength of [1, 0.75]) {
      for (const f of frames(FACES[label], strength, 10)) assert.equal(best(predictFace(model, f)), label, `${label} at ${strength}`);
    }
  }
});

test("an expression that looks like the relaxed face is not learned", () => {
  const data = all();
  data.angry = frames(FACES.neutral);              // "angry" with a blank face
  data.sad = frames(FACES.happy);                  // and "sad" with a smile
  const { model, rejected } = trainFaceModel(data);
  assert.deepEqual(rejected, ["angry", "sad"]);
  assert.deepEqual(Object.keys(model.centers), ["neutral", "happy", "surprise"]);
});

test("no model without a relaxed face and one clear expression", () => {
  assert.equal(trainFaceModel({ happy: frames(FACES.happy) }).model, null);
  assert.equal(trainFaceModel({ neutral: frames(FACES.neutral), happy: frames(FACES.neutral) }).model, null);
  assert.equal(trainFaceModel({ neutral: frames(FACES.neutral), happy: frames(FACES.happy, 1, MIN_SAMPLES - 1) }).model, null);
});

test("your model lifts an expression the general one missed", () => {
  const { model } = trainFaceModel(all());
  const moods = applyPersonal({ neutral: 0.45, angry: 0.1 }, predictFace(model, frames(FACES.angry, 0.9, 1)[0]));
  assert.ok(moods.angry > 0.5 && moods.angry > moods.neutral, JSON.stringify(moods));
});

test("a face it never learned barely changes anything", () => {
  const { model } = trainFaceModel(all());
  const odd = predictFace(model, { cheekPuff: 0.9, jawLeft: 0.9, mouthRight: 0.8, noseSneerLeft: 0.7 });
  assert.ok(odd.trust < 0.1, `trust ${odd.trust}`);
  const moods = applyPersonal({ smug: 0.5, neutral: 0.2 }, odd);
  assert.ok(Math.abs(moods.neutral - 0.2) < 0.1 && moods.smug === 0.5);
});

test("a hand sign still wins with a relaxed face", () => {
  const { model } = trainFaceModel(all());
  const moods = applyPersonal({ neutral: 0.45 }, predictFace(model, frames(FACES.neutral, 1, 1)[0]), { approval: 1, happy: 0.5 });
  assert.ok(moods.approval > moods.neutral, JSON.stringify(moods));
});

test("a saved model is read back, a damaged one is ignored", () => {
  const { model } = trainFaceModel(all());
  assert.deepEqual(readFaceModel(JSON.parse(JSON.stringify(model))), model);
  for (const bad of [null, "x", {}, { ...model, version: 2 }, { ...model, spread: [1] },
    { ...model, centers: { neutral: model.centers.neutral } }, { ...model, centers: { ...model.centers, evil: model.centers.happy } },
    { ...model, spread: model.spread.map(() => 0) }, { ...model, centers: { ...model.centers, happy: "no" } }]) {
    assert.equal(readFaceModel(bad), null);
  }
});
