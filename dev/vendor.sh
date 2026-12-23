#!/usr/bin/env bash
# Fetches the face, hand and emotion runtimes and models the page uses into
# web/vendor/, so the site does not depend on anyone else's server. To move to
# a newer version, change a number here and the matching one in web/app.js or
# web/emotion.js, run this, delete the old folder, then run the tests and
# dev/browser_smoke.py. Needs npm and curl.
set -euo pipefail

MEDIAPIPE=1.0.1
LITERT=2.5.3
MODELS=https://storage.googleapis.com/mediapipe-models

out="$(cd "$(dirname "$0")/.." && pwd)/web/vendor"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"

npm pack --silent "@mediapipe/tasks-vision@$MEDIAPIPE" >/dev/null
mkdir mp && tar xzf mediapipe-tasks-vision-*.tgz -C mp
dest="$out/mediapipe-$MEDIAPIPE"
mkdir -p "$dest/wasm"
grep -v '^//# sourceMappingURL' mp/package/vision_bundle.mjs > "$dest/vision_bundle.js"
cp mp/package/wasm/vision_wasm_internal.{js,wasm} "$dest/wasm/"

# LiteRT's own files import another package by name, which a browser cannot
# do, so they are joined into one file. The compat build runs everywhere.
npm init -y >/dev/null
npm install --silent --no-audit --no-fund "@litertjs/core@$LITERT" esbuild@0.23.1
dest="$out/litert-$LITERT"
mkdir -p "$dest"
echo 'export * from "@litertjs/core";' > entry.js
npx esbuild entry.js --bundle --format=esm --minify --legal-comments=inline --outfile="$dest/litert.js" --log-level=warning
cp node_modules/@litertjs/core/wasm/litert_wasm_compat_internal.{js,wasm} "$dest/"

mkdir -p "$out/models-1"
for name in face_landmarker hand_landmarker; do
  curl -fsS "$MODELS/$name/$name/float16/1/$name.task" -o "$out/models-1/$name.task"
done
curl -fsS https://www.apache.org/licenses/LICENSE-2.0.txt -o "$out/LICENSE-APACHE-2.0.txt"
du -sh "$out"
