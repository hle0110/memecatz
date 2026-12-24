# Status

Snapshot as of December 24, 2026. Check `git log --oneline -5` first, since anything below about pushes may be out of date.

## Where things stand

See `git log` for the current commit of `main`. Each change lands through a pull request with the four CI jobs and the Cloudflare Workers build green, and Cloudflare publishes `main` on its own. What is left before sharing the site widely is in `docs/LAUNCH.md`.

Cloudflare settings: the secret `GIPHY_API_KEY` is set and confirmed working (the site's `/api/config` returns it). The build variable `SKIP_DEPENDENCY_INSTALL` = `1` was being added under Settings, Builds; it is not yet confirmed. Without it, every build installs the desktop app's Python packages for nothing.

## Merged since October 4

1. PR #2, Daily challenge follow-up (`036d08f`). The daily prompts, number and streak use the player's local calendar date instead of UTC (`?date=` still overrides). A saved official result is kept only when its numbers are valid. During recalibration in a round the hint says "recalibrating, hold a relaxed face". Screen readers hear the prompt and the result but not the countdown digits. Code cleanups with no change in behavior, and docs headings fixed.
2. PR #3, pet library (`ec8ad53`). `web/pets/library.json`, read by both apps, lists clips per animal and mood. A mood with clips shows them in turn with a "Pet clip: ..." credit and never searches Giphy; every other mood uses Giphy as before. The web plays WebP in the reaction image and mp4 in a muted, looping video. The parity test checks both apps pick the same way. See `docs/PET_LIBRARY.md`.
3. PR #4, first clip (`274e8cc`). The documented WebP command failed with Homebrew's ffmpeg (no WebP encoder), so the doc now makes frames with ffmpeg and joins them with `img2webp`. A third permission, "licensed", allows openly licensed clips with their source page and license recorded. A hand the pet is reacting to is allowed in frame. First clip: dog stop, 3 s of a real dog's high five from KoolShooters on Pexels, 188,122 bytes, looping.

## December 1

1. Bug fixes (PR #15, `494d2b5`): pressing Start and Daily Play together, a camera that stops, browsers without camera access, late reaction loads, switching animals while loading, the streak with blocked storage and after flying west, and desktop snapshots in folders with non-English names. Checked with new tests, headless browser reproductions and one Daily challenge smoke run.
2. Launch work: phone layouts that fit one screen with larger touch targets, a readable footer, screen reader alerts for camera problems, updated privacy text, the shared link picture, `robots.txt`, a sitemap and `docs/LAUNCH.md`. The site stays in English.

## December 13: camera layout

The page is now a camera screen: the reaction fills it, your camera sits in a corner and takes the screen during a challenge round. Kept: free play, Daily challenge, the cats or dogs choice, Reset face. Removed from the web page: save snapshot, the sensitivity slider and detail button (`?debug=1` still works), and the on-page explanations (privacy moved to `privacy.html`). Added face stabilization, a 60 fps camera request and early model loading; in headless Chromium, Start to live fell from 6 to 13 seconds to under 0.3 seconds once models had loaded. A trained gesture model (MediaPipe GestureRecognizer) was tried and rejected: on 105 rotated, shrunk and dimmed sample hands the current rules got 105 right and the model 64.

## December 13: teach your face

Web only: Teach my face (`web/personal.js`, see `docs/ARCHITECTURE.md`). Tested on made-up expression data and by checking that a test video with one unchanging face is refused; the gain for a real person's face has not been measured. The desktop app does not have it.

## December 22: built to be left alone

See `docs/HANDOVER.md`. The face, hand and emotion tools are served by the site itself, with the public copies as backup; any pet clip shows when every reaction source is down; a Monday health check; the desktop launcher updates a clean git copy; the site can be added to a home screen; phones get their own share menu; issue forms. In headless Chromium with the site's security policy on, it ran with Google and jsDelivr blocked, with our own copies blocked, and with every outside service blocked. Bugs fixed: hands were not read while no face was in view, a dead image link left a gap of up to seven seconds, the last reaction showed behind the Start button, and the round result overlapped the caption.

## December 24: the emotion model reads tilted and dim faces

Measured with `dev/emotion_accuracy.py` on 3,589 labelled photos (the FER2013 private test set, kept out of the repository) that were not used for tuning. People agree with those labels only about 65% of the time.

| Condition | Before | After |
|---|---|---|
| Good light, level head | 65.8% | 66.5% |
| Head tilted 15 degrees | 63.9% | 66.0% |
| Head tilted 30 degrees | 54.4% | 65.9% |
| Dim light | 52.7% | 63.6% |
| Dim light, tilted 20 degrees | 49.5% | 63.1% |

"Before" is the website's old way of cutting out the face. Same model and no new download; a reading takes about 3 ms in headless Chromium, where the site's own code gave the same score as the desktop code on 225 photos. These are small gray photos with the tilt and dimness added by a script, so a real webcam may differ. HSEmotion B0 (8 MB) was also tried: 55.5% alone, 67.7% combined with the current model in good light, not worth its size and time here. The desktop app also no longer crashes when it quits during a detection.

## December 24: a new emotion model

Trained for this project and used by both apps (`dev/emotion_training/`). On the same held-out photos as above, which training never saw; 794 training photos that looked like test photos were removed first.

| Condition | Old model | New model |
|---|---|---|
| Good light, level head | 66.5% | 69.5% |
| Head tilted 15 degrees | 66.0% | 69.3% |
| Head tilted 30 degrees | 65.9% | 69.2% |
| Dim light | 63.6% | 69.5% |
| Dim light, tilted 20 degrees | 63.1% | 69.5% |

In good light, disgust went from 43% to 58%, neutral from 65% to 73%, fear from 40% to 46%, surprise from 74% to 77% and happy from 90% to 92%; angry (63% to 62%) and sad (55% to 54%) stayed about the same. The file grew from 93 KB to 761 KB, and a reading in headless Chromium from about 2.5 ms to 3.6 ms. A version twice as large was no better and is not used.

## Open

1. Five starter moods have no clips yet: cat stop, cat approval, dog approval, dog sad, dog suspicious.
2. Check the dog stop clip on the live site with a real camera and a real open palm. With a fake camera (below) it already plays in the reaction panel with its credit.
3. The Cloudflare build variable `SKIP_DEPENDENCY_INSTALL` = `1` is not confirmed.
4. The Giphy production key is still pending; the beta key allows 100 calls an hour for everyone.
5. Repository settings to decide: branch protection on `main` (require a pull request and passing checks, but no required review, since the owner merges their own PRs), automatic deletion of merged branches, and Dependabot security alerts.

## Maintenance

Dependabot (`.github/dependabot.yml`, PRs #6 and #13) checks the GitHub Actions in CI every week, and for Python packages sends security updates only: its first routine bumps (PRs #7 to #11, closed) raised minimum versions, which failed CI on Python 3.10 and would have dropped Intel Macs. Security updates need Dependabot alerts turned on in the repository settings. It opens its pull requests as dependabot[bot]; to keep every commit on `main` authored by hle0110, its updates are re-applied on a hle0110 branch rather than merged directly. The bundled runtimes in `web/vendor/` are not covered; `dev/vendor.sh` updates them. Merged branches were deleted on October 30. Pet clips have automatic checks and a preview sheet (`dev/pet_clips.py`, see `docs/PET_LIBRARY.md`); the dog stop clip passes them, with a visible loop seam (4.6x) because a high five cannot loop smoothly.

## Daily challenge

Web only, launched October 4, 2026 (`LAUNCH_DATE`, Daily #1), in `web/challenge.js`, wired into `web/app.js`, see `docs/ARCHITECTURE.md`. Face rounds score from the face alone and gesture rounds from the classified hand shape, so a fist cannot pass "Look angry!" and a smile cannot pass a hand round. Best result counts official runs only. Tested with the Node tests and the headless smoke runs in `docs/TESTING.md`: gesture and smile rounds pass, misses name the detected mood, official versus practice, reload keeps the streak, Skip, switching mode or pressing Stop mid run, blocked storage, the share image with and without the face, and The Cat API photos left out of the image. Not tested: any of it with a real face (in particular whether surprise, angry, sad and poker face are comfortable to reach within 6 seconds), the Copy button against a real clipboard, phones and Safari.

## Smoke runs on October 30

Against the live site at `19ff313`, with the fake camera from `dev/make_test_media.py`. Desktop (`--mock-giphy`): 347 frames at about 14 fps, searches followed the video's moods, snapshot saved. Browser free play (`--mock-giphy`): emotion model on, moods and Giphy searches followed the video, only the expected WebGPU warnings. Browser Daily challenge (`--mock-giphy --challenge`): the first four rounds passed in 0.9 s, "Look angry!" missed with "you looked happy instead", share image saved, no page problems; this is the first real-page run of the PR #2 frame loop. Dog stop clip: a fake camera frame with the test face and an open hand made the live page show `/pets/dog/stop-1.webp` in the reaction panel with the "Pet clip: KoolShooters on Pexels" credit and the stop caption, with no page errors.

## Never tested

A real webcam with a real face, real phones, Safari, Windows, and Intel Macs. Also never seen: an mp4 pet clip in a browser (the library has none), and the new screen reader behavior with a real screen reader. Everything else was tested with a fake camera video (see `docs/TESTING.md`). Firefox was checked only for loading and the security policy, because its fake camera has no face.

## Known limits

### Thin moods

Giphy has few real, on-mood results for some moods, so these repeat sooner: cat stop (about 10; dog stop now uses the pet library clip), cat approval (3 plus "cat smiling"), cat triumph (3 plus "cat smiling"), dog sad (8), dog suspicious (2 plus "dog side eye"), dog annoyed (10).

### Giphy results drift

The phrase table was checked by eye in October 2026. Re-run `dev/giphy_audit.py` every few months.

### Giphy beta key

The beta key allows 100 calls an hour for everyone. A public launch needs the production key (apply on the Giphy developer dashboard; it has a fee).

### Cat photo snapshots

The Cat API's image host sends no CORS header, so a snapshot with a backup cat photo saves the caption and a note instead of the photo. Giphy and Dog CEO images work.

### MediaPipe telemetry

MediaPipe tries to reach a Google logging host; the security policy blocks it, which leaves one console error per visit. Harmless, and better for privacy.

### Emotion model license

The 7-class model was trained for this project on FER2013 (`dev/emotion_training/`), as was the one it replaced. Check that dataset's terms before any commercial use.

## History (what was fixed and why)

| Area | Change |
|---|---|
| Desktop crash | Fresh installs pulled mediapipe 0.10.35, which removed `mp.solutions`; the app crashed at launch. Face and hands moved to the tasks API. Python 3.13 and 3.14 now work. |
| Intel Mac | Could not install at all (no ai-edge-litert wheel). Now uses tensorflow and mediapipe 0.10.21 there, Python 3.12 or older. |
| Web emotion model | Was never loaded, and LiteRT could not load anyway (bare import). Fixed with `emotion.load()` and the jsDelivr `+esm` build. |
| Parity | Gesture rules were not a true port (thresholds, deadzone, aspect ratio); gray conversion differed from cv2. Both now exact and tested. |
| Frame rate | Calibration, drift and smoothing were per frame on web; now time based. |
| Giphy | The old worker proxied and cached Giphy, which Giphy forbids. Now the browser calls Giphy directly; desktop keeps Giphy media in memory only and plays it animated. |
| Precision | One generic phrase per mood returned cartoons, people and generated cats. Replaced by a checked table of phrases with depth limits (`docs/REACTIONS.md`). |
| Site | Security headers, 404 page, favicon, privacy and how-it-works text, Stop and Save snapshot buttons, "can't see your face" message, accessibility basics. |
| Desktop | Opt-in saved profiles (`--save-profile`), clean snapshots, background reaction switching, OpenAI timeouts and non-blocking vision calls, a launcher that repairs a broken `.venv`. |
| CI | Quick job plus full installs on Python 3.10, 3.12, 3.14; Linux needs `libegl1 libgles2`. |

## Backlog (ideas)

| Idea | Notes |
|---|---|
| Custom domain | Workers Custom Domains need the domain's DNS on Cloudflare. Cloudflare Registrar is simplest; a domain bought at IONOS works after moving its nameservers to Cloudflare. |
| Giphy production key | Needed before sharing the site widely. |
| Clip recording | MediaRecorder on a composite canvas; same CORS limits as snapshots. |
| Session gallery | Best reactions of this visit, kept in the page only. |
| Opt-in accuracy feedback | "Right mood?" thumbs, storing only the mood vector and answer (Workers KV or D1). Needs a privacy note. |
| Own curated library | Started: the pet library (`docs/PET_LIBRARY.md`) has one clip, dog stop. Next: the five empty starter moods (see Open). |
| Cookieless analytics | Cloudflare Web Analytics. |
| Social preview image | `og:image` once the final domain is known. |
| Smarter backup photos | Pexels search (free, 200 requests an hour, 20,000 a month, attribution required) instead of random Cat API photos, only while Giphy is rate limited. |
| Any-animal mode | Tested: Giphy "animal" searches mostly return cats anyway, so low value. |
