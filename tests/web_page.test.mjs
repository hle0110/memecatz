// Run with: node --test tests/web_page.test.mjs
// Checks the static page: every local file it points at exists, the shared
// link picture matches what the page says about it, and ids used by app.js are
// there.
import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync, statSync } from "node:fs";

const web = (name) => new URL(`../web/${name}`, import.meta.url);
const read = (name) => readFileSync(web(name), "utf8");
const html = read("index.html");
const SITE = "https://memecatz.lhieu020304.workers.dev/";
const meta = (key) => html.match(new RegExp(`<meta (?:property|name)="${key}" content="([^"]*)"`))?.[1];

// Width and height from a JPEG's start-of-frame segment.
function jpegSize(bytes) {
  for (let i = 2; i + 9 < bytes.length;) {
    const marker = bytes[i + 1];
    if (marker >= 0xc0 && marker <= 0xc3) return [bytes.readUInt16BE(i + 7), bytes.readUInt16BE(i + 5)];
    i += 2 + bytes.readUInt16BE(i + 2);
  }
  return null;
}

test("every local file the page links to exists", () => {
  const links = [...html.matchAll(/<(?:link|script|img|video|source)[^>]*?(?:href|src)="([^"]+)"/g)].map((m) => m[1]);
  const local = links.filter((l) => !/^https?:/.test(l));
  assert.ok(local.includes("style.css") && local.includes("app.js") && local.includes("apple-touch-icon.png"));
  for (const link of local) assert.ok(existsSync(web(link)), `${link} is missing`);
});

test("the shared link picture is there, 1200x630 and small", () => {
  assert.equal(meta("og:image"), `${SITE}social.jpg`);
  assert.equal(meta("twitter:card"), "summary_large_image");
  assert.deepEqual(jpegSize(readFileSync(web("social.jpg"))), [Number(meta("og:image:width")), Number(meta("og:image:height"))]);
  assert.ok(statSync(web("social.jpg")).size < 300 * 1024);
});

test("our own copies of the face tools match the versions the page asks for", () => {
  const mediapipe = read("app.js").match(/MEDIAPIPE_VERSION = "([^"]+)"/)[1];
  const litert = read("emotion.js").match(/LITERT_VERSION = "([^"]+)"/)[1];
  for (const file of [`mediapipe-${mediapipe}/vision_bundle.js`, `mediapipe-${mediapipe}/wasm/vision_wasm_internal.js`,
    `mediapipe-${mediapipe}/wasm/vision_wasm_internal.wasm`, `litert-${litert}/litert.js`,
    `litert-${litert}/litert_wasm_compat_internal.js`, `litert-${litert}/litert_wasm_compat_internal.wasm`,
    "models-1/face_landmarker.task", "models-1/hand_landmarker.task"]) {
    assert.ok(existsSync(web(`vendor/${file}`)), `${file} is missing: run dev/vendor.sh`);
    assert.ok(statSync(web(`vendor/${file}`)).size < 25 * 1024 * 1024, `${file} is over Cloudflare's 25 MB limit`);
  }
});

test("the home screen icons exist", () => {
  for (const icon of JSON.parse(read("manifest.webmanifest")).icons) assert.ok(existsSync(web(icon.src)), icon.src);
});

test("canonical, sitemap and robots name the same address", () => {
  assert.ok(html.includes(`<link rel="canonical" href="${SITE}">`));
  assert.equal(meta("og:url"), SITE);
  assert.ok(read("sitemap.xml").includes(`<loc>${SITE}</loc>`));
  assert.ok(read("robots.txt").includes(`Sitemap: ${SITE}sitemap.xml`));
});

test("every element app.js looks up is on the page", () => {
  const ids = [...read("app.js").matchAll(/\bel\("([^"]+)"\)/g)].map((m) => m[1]);
  assert.ok(ids.length > 30);
  for (const id of ids) assert.ok(html.includes(`id="${id}"`), `#${id} is missing`);
});
