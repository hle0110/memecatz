// Run with: node --test tests/web_stabilize.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { OneEuro, Stabilizer, faceBox, MAX_ZOOM, MIN_ZOOM } from "../web/stabilize.js";

const spread = (values) => Math.max(...values) - Math.min(...values);
const box = (cx, cy, h = 0.4) => ({ cx, cy, h });
const run = (s, frames, make, wide = false) =>
  Array.from({ length: frames }, (_, i) => s.update(make(i), 1 / 30, 4 / 3, 4 / 3, wide));

test("shake is mostly removed", () => {
  const f = new OneEuro();
  const shaky = Array.from({ length: 120 }, (_, i) => 0.5 + (i % 2 ? 0.01 : -0.01));
  const out = shaky.map((v) => f.filter(v, 1 / 60)).slice(60);
  assert.ok(spread(out) < spread(shaky) / 5, `left ${spread(out)}`);
});

test("a real move is followed within half a second", () => {
  const f = new OneEuro();
  for (let i = 0; i < 30; i++) f.filter(0.3, 1 / 30);
  let v = 0;
  for (let i = 0; i < 15; i++) v = f.filter(0.7, 1 / 30);
  assert.ok(Math.abs(v - 0.7) < 0.05, `got ${v}`);
});

test("the picture never shows past its own edge", () => {
  for (const [cx, cy, h] of [[0, 0, 0.1], [1, 1, 0.1], [0.9, 0.1, 0.9], [0.5, 0.5, 0.4]]) {
    const s = new Stabilizer();
    for (const t of run(s, 90, () => box(cx, cy, h))) {
      assert.ok(t.scale >= MIN_ZOOM - 1e-9 && t.scale <= MAX_ZOOM + 1e-9);
      const room = (t.scale - 1) / 2 + 1e-9;
      assert.ok(Math.abs(t.x) <= room && Math.abs(t.y) <= room);
    }
  }
});

test("the picture follows the face the mirrored way", () => {
  // A face on the camera's left shows on the right of a mirrored picture, so
  // the picture moves left to bring it back to the middle.
  const t = run(new Stabilizer(), 90, () => box(0.3, 0.5)).at(-1);
  assert.ok(t.x < 0, `x ${t.x}`);
  assert.ok(Math.abs(t.y) < 1e-6);
});

test("it eases back to the whole picture for hands or a lost face", () => {
  for (const [make, wide] of [[() => box(0.3, 0.3), true], [() => null, false]]) {
    const s = new Stabilizer();
    run(s, 90, () => box(0.3, 0.3));
    const t = run(s, 300, make, wide).at(-1);
    assert.ok(t.scale < 1.01 && Math.abs(t.x) < 0.01 && Math.abs(t.y) < 0.01, JSON.stringify(t));
  }
});

test("faceBox gives the middle and height of the landmarks", () => {
  const b = faceBox([{ x: 0.2, y: 0.1 }, { x: 0.6, y: 0.5 }, { x: 0.4, y: 0.3 }]);
  assert.ok(Math.abs(b.cx - 0.4) < 1e-9 && Math.abs(b.cy - 0.3) < 1e-9 && Math.abs(b.h - 0.4) < 1e-9);
});
