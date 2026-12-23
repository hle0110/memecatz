"""
Checks that the live site and everything it relies on still answers.

  python dev/health_check.py [site address]

Runs every Monday from .github/workflows/health.yml; when it fails, GitHub
emails the repository owner. A BROKEN line needs fixing. A DEGRADED line means
a backup is covering for it, and does not fail the run. Uses one Giphy search.
Standard library only.
"""

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

SITE = (sys.argv[1] if len(sys.argv) > 1 else "https://memecatz.lhieu020304.workers.dev").rstrip("/")
broken = []


def get(url, method="GET", limit=2_000_000):
    request = urllib.request.Request(url, method=method, headers={"User-Agent": "memecatz-health-check"})
    for attempt in (1, 2):      # one retry, so a passing hiccup is not reported
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, dict(response.headers), response.read(limit)
        except urllib.error.HTTPError as error:
            if attempt == 2 or error.code < 500:
                return error.code, dict(error.headers), b""
        except OSError as error:
            if attempt == 2:
                return 0, {}, str(error).encode()


def report(ok, name, detail="", backup=None):
    if ok:
        print(f"OK        {name}")
    elif backup:
        print(f"DEGRADED  {name}: {detail} ({backup} covers this)")
    else:
        print(f"BROKEN    {name}: {detail}")
        broken.append(name)


def as_json(body):
    try:
        return json.loads(body)
    except ValueError:
        return None


status, headers, body = get(SITE + "/")
page = body.decode("utf-8", "replace")
report(status == 200 and "MemeCatz" in page, "home page", f"status {status}")
names = {name.lower() for name in headers}
report("content-security-policy" in names, "security headers", "missing")

scripts = ["app.js", "emotion.js", "reactions.js", "challenge.js", "face.js", "mood.js", "captions.js",
           "personal.js", "stabilize.js", "emotion_model_quantized.tflite", "pets/library.json"]
local = [link for link in re.findall(r'(?:href|src)="([^"#]+)"', page) if not link.startswith("http") and link != "./"]
_, _, app = get(SITE + "/app.js")
_, _, emotion = get(SITE + "/emotion.js")
mediapipe = re.search(rb'MEDIAPIPE_VERSION = "([^"]+)"', app)
litert = re.search(rb'LITERT_VERSION = "([^"]+)"', emotion)
if mediapipe and litert:
    m, l = mediapipe.group(1).decode(), litert.group(1).decode()
    scripts += [f"vendor/mediapipe-{m}/vision_bundle.js", f"vendor/mediapipe-{m}/wasm/vision_wasm_internal.wasm",
                f"vendor/litert-{l}/litert.js", f"vendor/litert-{l}/litert_wasm_compat_internal.wasm",
                "vendor/models-1/face_landmarker.task", "vendor/models-1/hand_landmarker.task"]
else:
    report(False, "runtime versions", "not found in app.js and emotion.js")
for path in sorted(set(scripts + local)):
    status, _, _ = get(f"{SITE}/{path}", method="HEAD")
    report(status == 200, path, f"status {status}")

status, _, body = get(SITE + "/api/config")
config = as_json(body) or {}
key = config.get("giphyKey")
report(status == 200, "/api/config", f"status {status}")
PHOTOS = "the backup photos"
if key:
    query = urllib.parse.urlencode({"api_key": key, "q": "happy cat", "limit": 1, "rating": "g"})
    status, _, body = get("https://api.giphy.com/v1/gifs/search?" + query)
    found = (as_json(body) or {}).get("data")
    report(status == 200 and bool(found), "Giphy", f"status {status}", backup=PHOTOS)
else:
    report(False, "Giphy", "no key configured", backup=PHOTOS)

status, _, body = get("https://api.thecatapi.com/v1/images/search?limit=1")
report(status == 200 and bool(as_json(body)), "The Cat API", f"status {status}", backup="Giphy")
status, _, body = get("https://dog.ceo/api/breed/pug/images/random/1")
report(status == 200 and (as_json(body) or {}).get("status") == "success", "Dog CEO", f"status {status}", backup="Giphy")

print(f"\n{len(broken)} broken" if broken else "\nthe site is healthy")
sys.exit(1 if broken else 0)
