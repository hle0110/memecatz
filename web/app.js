// MemeCatz for the browser. The camera stream never leaves the page. Outside
// calls are for the reaction media only (Giphy, or The Cat API / Dog CEO). The
// face, hand and emotion runtimes come from this site (web/vendor/), with the
// public copies used only if those fail.

import { combine, topTags } from "./mood.js";
import {
  FaceCalibrator, expressionStrengths, neutralStrength, activeOnly,
  classifyGesture, tagsFromGestures, setSensitivity, rateAdjustedAlpha,
} from "./face.js";
import { ReactionSource, PET_LIBRARY_URL } from "./reactions.js";
import { captionFor } from "./captions.js";
import { EmotionDetector } from "./emotion.js";
import { Stabilizer, faceBox } from "./stabilize.js";
import { TEACH_STEPS, MIN_SAMPLES, trainFaceModel, predictFace, applyPersonal, readFaceModel } from "./personal.js";
import {
  PROMPTS, ROUND_LIMIT_MS, RoundTimer, dailyPrompts, dailyNumber, parsePromptList, isDateString,
  localDateString, scoreRun, formatSeconds, shareText, recordResult, currentStreak, isOfficialDone,
  normalizeStore, bestRoundIndex, faceOnlyVector, roundSignal,
} from "./challenge.js";

// Face runs on every new camera frame. Hands and the emotion model change more
// slowly and each cost a model run on the main thread, so they are throttled.
const MIN_PROCESS_MS = 28;      // a 60 fps camera is analysed every other frame
const HAND_INTERVAL_MS = 100;
const EMOTION_INTERVAL_MS = 100;
const MOOD_SWITCH_COOLDOWN_MS = 1800;
const SAME_MOOD_ROTATE_MS = 7000;
const MOOD_TOP_LIMIT = 3;
const FACE_LOST_MS = 1000;

// Mood smoothing, defined per 1/30 s and scaled by real elapsed time so a
// 60 fps camera and a 15 fps phone camera feel the same. Expression strengths
// are continuous, so this can react faster than the desktop app (0.35 per
// 0.15 s step) without getting jumpy.
const MOOD_SMOOTHING_ALPHA = 0.6;
const MOOD_SMOOTHING_REFERENCE_S = 1 / 30;
const MOOD_FLOOR = 0.06;            // desktop uses 0.12
const DEFAULT_SENSITIVITY = 1.3;

// Exact versions, so a new release can never change the site without a deploy.
const MEDIAPIPE_VERSION = "1.0.1";
const own = (path) => new URL(`./vendor/${path}`, import.meta.url).href;
const PUBLIC_RUNTIME = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}`;
const PUBLIC_MODELS = "https://storage.googleapis.com/mediapipe-models";
// Tried in order; either one alone is enough. Kept up to date by dev/vendor.sh.
const MODEL_SOURCES = [
  {
    module: own(`mediapipe-${MEDIAPIPE_VERSION}/vision_bundle.js`),
    wasm: own(`mediapipe-${MEDIAPIPE_VERSION}/wasm`),
    face: own("models-1/face_landmarker.task"),
    hand: own("models-1/hand_landmarker.task"),
  },
  {
    module: `${PUBLIC_RUNTIME}/vision_bundle.mjs`,
    wasm: `${PUBLIC_RUNTIME}/wasm`,
    face: `${PUBLIC_MODELS}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
    hand: `${PUBLIC_MODELS}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
  },
];

const params = new URLSearchParams(location.search);
const FORCE_CPU = params.has("cpu");
// Testing hooks for the daily challenge: ?prompts=happy,approval sets the
// prompts (such runs are always practice) and ?date=2026-10-04 sets the day.
const PROMPT_OVERRIDE = parsePromptList(params.get("prompts"));
const DATE_OVERRIDE = isDateString(params.get("date")) ? params.get("date") : null;
const STORE_KEY = "memecatz.daily";
const COUNTDOWN_MS = 3000;
const RESULT_MS = 3500;
const RETRY_PICK_MS = 300;
const RETRY_IMAGE_MS = 1500;

const el = (id) => document.getElementById(id);
const video = el("webcam");
const reactionImg = el("reaction");
const reactionImgNext = el("reaction-next");
const reactionClip = el("reaction-clip");
const placeholder = el("placeholder");
const capTop = el("cap-top");
const capBottom = el("cap-bottom");
const statusLine = el("status");
const moodLine = el("mood");
const startBtn = el("start");
const stopBtn = el("stop");
const recalBtn = el("recalibrate");
const animalSel = el("animal");
const stage = el("stage");
const debugPanel = el("debug");
const camFrame = el("cam-frame");
const teachBtn = el("teach");
const forgetBtn = el("forget");
const stabilizer = new Stabilizer();
const attributionEl = el("attribution");

const calibrator = new FaceCalibrator();
const reactions = new ReactionSource(animalSel ? animalSel.value : "cat");
// The own-pet library (docs/PET_LIBRARY.md). Without it, Giphy as usual.
fetch(PET_LIBRARY_URL)
  .then((res) => (res.ok ? res.json() : null))
  .then((library) => reactions.setLibrary(library))
  .catch((err) => console.warn("pet library not loaded:", err && err.message ? err.message : err));
const emotion = new EmotionDetector();

let faceLandmarker = null;
let handLandmarker = null;
let delegateUsed = null;
let running = false;
let stream = null;
let frameHandle = null;
let lastVideoTime = -1;
let lastFrameAt = null;
let smoothed = {};
let smoothedFace = {};        // face signals only, for challenge face rounds
let lastHandDetect = 0;
let lastEmotionDetect = 0;
let lastFerScores = null;
let emotionBusy = false;
let faceEpoch = 0;            // bumped when the face is lost, drops late results
let lastGestureTags = {};
let lastGestures = [];        // hand shapes from the latest hand check
let overlayCtx = null;
let lastSwitch = 0;
let lastRotate = 0;
let lastMoodKey = null;
let currentEntry = null;      // last picked, may still be loading
let currentCaption = null;
let displayedEntry = null;    // what is on screen right now
let displayedCaption = null;
let showingPrimary = true;
let lastFaceSeen = 0;
let missedFaceFrames = 0;
let debugOn = params.has("debug");
const FACE_KEY = "memecatz.face";   // your taught expressions, numbers only
const TEACH_READY_MS = 2500;        // time to make the face
const TEACH_HOLD_MS = 1500;         // then it is measured
const TEACH_LOST_MS = 500;          // a shorter loss of the face is ignored
let personal = loadFaceModel();
let teaching = null;                // the lesson in progress
let mode = "free";
let challenge = null;         // the daily run in progress
let lastRun = null;           // the last finished run, for sharing

// Exponential moving average over the mood vector, same as smooth_mood_vector.
export function smoothMoodVector(previous, current, alpha) {
  const out = {};
  const tags = new Set([...Object.keys(previous), ...Object.keys(current)]);
  for (const tag of tags) {
    const p = previous[tag] || 0;
    const c = current[tag] || 0;
    out[tag] = p + alpha * (c - p);
  }
  return out;
}

const MOOD_WORDS = {
  happy: "happy", sad: "sad", angry: "angry", surprise: "surprised", fear: "scared",
  disgust: "grossed out", neutral: "neutral", smug: "smug", confused: "confused",
  mischief: "up to something", annoyed: "annoyed", approval: "approving",
  disapproval: "disapproving", chill: "chill", suspicious: "suspicious",
  triumph: "triumphant", anxious: "anxious", bored: "bored", mocking: "unimpressed",
  stop: "like you're saying stop", determined: "determined", focused: "focused",
};

function friendlyMood(ranked) {
  if (!ranked.length) return "";
  const [tag, score] = ranked[0];
  if (tag === "neutral") return "you look calm";
  const word = MOOD_WORDS[tag] || tag.replace(/_/g, " ");
  const strength = score > 0.7 ? "very " : score > 0.35 ? "" : "a little ";
  return `you look ${word.startsWith("like ") ? "" : strength}${word}`;
}

function friendlyError(err) {
  const name = err && err.name;
  if (name === "NoCameraApi")
    return "this browser can't use the camera. open this page in Safari, Chrome, Firefox or Edge.";
  if (err && err.stage === "models")
    return "could not download the face and hand models. check your connection, then reload the page.";
  if (name === "NotAllowedError" || name === "PermissionDeniedError")
    return "camera permission was denied. allow it in your browser's site settings, then press Start again.";
  if (name === "NotFoundError" || name === "DevicesNotFoundError")
    return "no camera was found on this device.";
  if (name === "NotReadableError" || name === "TrackStartError")
    return "the camera is in use by another app. close it and press Start again.";
  return `could not start: ${err && err.message ? err.message : err}`;
}

// Said once by screen readers. The status line changes too often to announce.
function announce(text) {
  const node = el("alert");
  if (node) node.textContent = text;
}

let lastStatus = "";
function setStatus(text) {
  if (statusLine && text !== lastStatus) {
    statusLine.textContent = text;
    lastStatus = text;
  }
}

let lastMoodText = "";
function setMoodText(text) {
  if (moodLine && text !== lastMoodText) {
    moodLine.textContent = text;
    lastMoodText = text;
  }
}

// GPU first, CPU if the GPU path is unavailable on this device or browser.
async function createWithFallback(Task, vision, options) {
  const delegates = FORCE_CPU ? ["CPU"] : ["GPU", "CPU"];
  let lastErr = null;
  for (const delegate of delegates) {
    try {
      const task = await Task.createFromOptions(vision, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate },
      });
      return { task, delegate };
    } catch (err) {
      lastErr = err;
      console.warn(`${delegate} delegate failed, trying the next option:`, err && err.message ? err.message : err);
    }
  }
  throw lastErr;
}

// Shared by the early preload and by Start, so nothing downloads twice. A
// failed load is forgotten, so the next Start tries again.
let modelsLoading = null;

function loadModels() {
  if (!modelsLoading) {
    modelsLoading = fetchModels().catch((err) => { modelsLoading = null; throw err; });
  }
  return modelsLoading;
}

// Fetches the models while the visitor reads the page, so Start is quick.
// Skipped when the browser asks to save data or the connection is very slow.
function preload() {
  const net = navigator.connection;
  if (net && (net.saveData || /2g/.test(net.effectiveType || ""))) return;
  loadModels().catch((err) => console.warn("preload failed, will retry on Start:", err && err.message ? err.message : err));
  emotion.load();
}

async function fetchModels() {
  let lastErr = null;
  for (const source of MODEL_SOURCES) {
    try {
      await fetchModelsFrom(source);
      return;
    } catch (err) {
      lastErr = err;
      console.warn("face tools did not load, trying the next copy:", err && err.message ? err.message : err);
    }
  }
  throw lastErr;
}

async function fetchModelsFrom(source) {
  const { FilesetResolver, FaceLandmarker, HandLandmarker } = await import(source.module);
  const vision = await FilesetResolver.forVisionTasks(source.wasm);

  const [face, hand] = await Promise.all([
    faceLandmarker ? null : createWithFallback(FaceLandmarker, vision, {
      baseOptions: { modelAssetPath: source.face },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
    }),
    handLandmarker ? null : createWithFallback(HandLandmarker, vision, {
      baseOptions: { modelAssetPath: source.hand },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.6,
    }),
  ]);
  if (face) {
    faceLandmarker = face.task;
    delegateUsed = face.delegate;
  }
  if (hand) handLandmarker = hand.task;
}

async function startCamera() {
  // Missing on pages opened inside some apps, and on insecure (http) pages.
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw Object.assign(new Error("no camera API"), { name: "NoCameraApi" });
  }
  stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 60 }, facingMode: "user" },
    audio: false,
  });
  // Fires when the camera is unplugged or its permission is taken away, not
  // when this page stops it.
  const opened = stream;
  for (const track of opened.getVideoTracks()) {
    track.addEventListener("ended", () => { if (stream === opened) cameraLost(); });
  }
  video.srcObject = stream;
  await video.play();
}

const CAMERA_LOST = "the camera stopped. check it is connected and allowed, then press Start again.";
let cameraEnded = false;

function cameraLost() {
  if (running) {
    stop();
    setStatus(CAMERA_LOST);
    announce(CAMERA_LOST);
  } else {
    cameraEnded = true;     // still starting: startUp() reports it
  }
}

function stopCamera() {
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  video.srcObject = null;
}

// Every swap gets a number. A load that finishes after a newer swap, or after
// the panel was cleared, is ignored. loadingSince lets free play wait for a
// slow download instead of replacing it before it can show.
let swapSeq = 0;
let loadingSince = 0;
const SLOW_LOAD_LIMIT_MS = 10000;

// Caption, attribution (or a pet clip's credit) and media change together,
// once the media is ready.
function showReactionText(entry, caption) {
  capTop.textContent = caption.top;
  capBottom.textContent = caption.bottom;
  if (attributionEl) attributionEl.textContent = entry.attribution || "";
  displayedEntry = entry;
  displayedCaption = caption;
  placeholder.classList.add("hidden");
}

function hideClip() {
  reactionClip.classList.remove("visible");
  reactionClip.pause();
}

// Own-pet mp4 clips play muted and looping in their own video element.
function showClip(entry, caption, seq, onFail) {
  reactionClip.onloadeddata = () => {
    if (seq !== swapSeq) return;
    loadingSince = 0;
    showReactionText(entry, caption);
    reactionClip.classList.add("visible");
    reactionImg.classList.remove("visible");
    reactionImgNext.classList.remove("visible");
    reactionClip.play().catch(() => {});
  };
  reactionClip.onerror = () => {
    if (seq !== swapSeq) return;
    loadingSince = 0;
    console.warn("pet clip failed to load, trying another");
    onFail();
  };
  reactionClip.setAttribute("aria-label", entry.name || "a real cat or dog reacting");
  reactionClip.src = entry.url;
}

// onFail: what to do when the picture cannot be loaded at all.
function swapReaction(entry, caption, onFail) {
  const seq = ++swapSeq;
  loadingSince = Date.now();
  if (entry.type === "mp4") {
    showClip(entry, caption, seq, onFail);
    return;
  }
  // Crossfade by fading the incoming image in over the outgoing one.
  const incoming = showingPrimary ? reactionImgNext : reactionImg;
  const outgoing = showingPrimary ? reactionImg : reactionImgNext;
  incoming.onload = () => {
    if (seq !== swapSeq) return;
    loadingSince = 0;
    showReactionText(entry, caption);
    incoming.classList.add("visible");
    outgoing.classList.remove("visible");
    hideClip();
    showingPrimary = !showingPrimary;
  };
  incoming.onerror = () => {
    if (seq !== swapSeq) return;
    // A CORS-mode load can fail if the image host skips its CORS header on a
    // cached copy. Try once more as a normal image: it still shows, it just
    // cannot go into the share image.
    if (entry.cors) {
      entry.cors = false;
      incoming.removeAttribute("crossorigin");
      incoming.src = entry.url;
      return;
    }
    loadingSince = 0;
    console.warn("reaction image failed to load, trying another");
    onFail();
  };
  // Sources that send CORS headers are loaded in CORS mode so the share image
  // can include them. This has to be set before src.
  if (entry.cors) incoming.crossOrigin = "anonymous";
  else incoming.removeAttribute("crossorigin");
  incoming.alt = entry.name || "a real cat or dog reacting";
  incoming.src = entry.url;
}

function updateReaction(moodTags, now) {
  const moodKey = moodTags.length ? moodTags[0] : "neutral";
  const changed = moodKey !== lastMoodKey;
  const cooled = now - lastSwitch > MOOD_SWITCH_COOLDOWN_MS;
  const rotateDue = now - lastRotate > SAME_MOOD_ROTATE_MS;

  if (!((changed && cooled) || (!changed && rotateDue))) return;
  if (loadingSince && now - loadingSince < SLOW_LOAD_LIMIT_MS) return;

  const pick = reactions.pick(moodTags, currentEntry ? currentEntry.key : null);
  if (!pick) {
    // Nothing real available yet. Say so rather than showing something fake.
    if (!currentEntry) {
      placeholder.classList.remove("hidden");
      placeholder.textContent = "connecting for a real reaction...";
    }
    return;
  }

  currentCaption = captionFor(moodKey, currentCaption);
  // A dead link is replaced after a short pause, not at the next rotation.
  swapReaction(pick, currentCaption, () => { lastRotate = Date.now() - SAME_MOOD_ROTATE_MS + RETRY_IMAGE_MS; });

  currentEntry = pick;
  lastSwitch = now;
  lastRotate = now;
  lastMoodKey = moodKey;
}

// Live readout of what the face is producing. Open with ?debug=1. This is the
// thing to read when moods feel wrong.
function renderDebug(info) {
  if (!debugOn || !debugPanel) return;

  const fmt = (obj, n = 6) =>
    Object.entries(obj || {})
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, n)
      .map(([k, v]) => `${k} ${v.toFixed(3)}`)
      .join("\n") || "(none)";

  const emotionState = emotion.ready ? (info.fer ? fmt(info.fer, 7) : "(waiting for a face)")
    : emotion.failed ? "(could not load, using face signals only)" : "(loading)";

  debugPanel.textContent =
    `runtime: ${delegateUsed || "?"}  camera: ${video.videoWidth}x${video.videoHeight}  fps: ${info.fps.toFixed(0)}` +
    "\n\nbiggest blendshape deltas\n" + (info.deltas ? fmt(info.deltas) : "(calibrating)") +
    "\n\nexpression strengths\n" + fmt(info.auTags, 8) +
    "\n\nemotion model (7 classes)\n" + emotionState +
    "\n\nneutral strength (used only without the emotion model)\n" + info.neutral.toFixed(3) +
    "\n\ngesture tags\n" + fmt(info.gestureTags) +
    "\n\nmood this frame\n" + fmt(info.vector) +
    "\n\nsmoothed and ranked\n" + (info.ranked.map(([t, s]) => `${t} ${s.toFixed(3)}`).join("\n") || "(none)") +
    "\n\ncaption mood: " + (info.ranked.length ? info.ranked[0][0] : "neutral");
}

function drawMesh(landmarks) {
  if (!overlayCtx) return;
  const c = overlayCtx.canvas;
  // Phones can change the camera resolution when rotated; keep the overlay in step.
  if (video.videoWidth && (c.width !== video.videoWidth || c.height !== video.videoHeight)) {
    c.width = video.videoWidth;
    c.height = video.videoHeight;
  }
  overlayCtx.clearRect(0, 0, c.width, c.height);
  if (!debugOn || !landmarks || !landmarks.length) return;

  // Mirrored to match the flipped video so the dots sit on your face.
  overlayCtx.fillStyle = "rgba(120, 224, 143, 0.75)";
  for (const p of landmarks) {
    overlayCtx.fillRect((1 - p.x) * c.width, p.y * c.height, 1.6, 1.6);
  }
}

// Moves the picture (not what the models read) to keep the face steady. Hands
// in view or a hand round ease it back out so they are not cropped away.
function stabilize(landmarks, dt) {
  const view = camFrame.parentElement;
  if (!view.clientHeight || !video.videoHeight) return;
  const wantsHands = lastGestures.length > 0 ||
    !!(challenge && PROMPTS[challenge.prompts[challenge.index]].kind === "gesture");
  const t = stabilizer.update(landmarks ? faceBox(landmarks) : null, dt,
    video.videoWidth / video.videoHeight, view.clientWidth / view.clientHeight, wantsHands);
  camFrame.style.transform =
    `translate(${(t.x * 100).toFixed(2)}%, ${(t.y * 100).toFixed(2)}%) scale(${t.scale.toFixed(3)})`;
}

let fpsValue = 0;
function processFrame(nowMs) {
  if (lastFrameAt !== null && nowMs - lastFrameAt < MIN_PROCESS_MS) return;
  const dt = lastFrameAt === null ? 0 : (nowMs - lastFrameAt) / 1000;
  lastFrameAt = nowMs;
  if (dt > 0) fpsValue = fpsValue ? fpsValue * 0.9 + (1 / dt) * 0.1 : 1 / dt;

  const now = Date.now();
  let auTags = {};
  let strengths = null;
  let neutral = 1;
  let deltas = null;
  let faceFound = false;

  // The hand and emotion models each cost tens of milliseconds, so they never
  // run on the same frame; whichever has waited longer goes first.
  const handWaiting = now - lastHandDetect;
  const emotionWaiting = now - lastEmotionDetect;
  // Without a face the emotion model has nothing to read, so it must not hold
  // up the hands.
  const emotionCanRun = emotion.ready && !emotionBusy && missedFaceFrames === 0 && emotionWaiting >= EMOTION_INTERVAL_MS;
  const handTurn = handWaiting >= HAND_INTERVAL_MS && (!emotionCanRun || handWaiting >= emotionWaiting);

  try {
    const faceResult = faceLandmarker.detectForVideo(video, nowMs);
    const shapes = faceResult.faceBlendshapes && faceResult.faceBlendshapes[0];
    const landmarks = faceResult.faceLandmarks && faceResult.faceLandmarks[0];
    drawMesh(landmarks);
    stabilize(landmarks, dt);

    // Emotion model, throttled, never two runs at once: the model and its
    // scratch canvas are shared state.
    if (!handTurn && emotionCanRun && landmarks) {
      lastEmotionDetect = now;
      emotionBusy = true;
      const epoch = faceEpoch;
      emotion.detect(video, landmarks)
        .then((scores) => { if (scores && epoch === faceEpoch) lastFerScores = scores; })
        .catch((err) => console.warn("emotion frame skipped:", err && err.message ? err.message : err))
        .finally(() => { emotionBusy = false; });
    }

    if (shapes && shapes.categories) {
      faceFound = true;
      lastFaceSeen = now;
      missedFaceFrames = 0;
      const raw = {};
      for (const cat of shapes.categories) raw[cat.categoryName] = cat.score;
      deltas = calibrator.update(raw, nowMs);
      if (deltas) {
        strengths = expressionStrengths(deltas);
        auTags = activeOnly(strengths);
        neutral = neutralStrength(strengths);
      }
    }
  } catch (err) {
    console.warn("face frame skipped:", err.message);
  }

  if (handTurn) {
    lastHandDetect = now;
    try {
      const handResult = handLandmarker.detectForVideo(video, nowMs);
      const gestures = [];
      for (const lm of handResult.landmarks || []) {
        const g = classifyGesture(lm, video.videoWidth, video.videoHeight);
        if (g) gestures.push(g);
      }
      lastGestures = gestures;
      lastGestureTags = tagsFromGestures(gestures);
    } catch (err) {
      console.warn("hand frame skipped:", err.message);
    }
  }

  if (!faceFound) {
    lastFerScores = null;
    faceEpoch += 1;
    missedFaceFrames += 1;
    // Needs several frames in a row, so a slow device that takes over a second
    // per frame does not flash this message while your face is in view.
    if (missedFaceFrames >= 3 && now - lastFaceSeen > FACE_LOST_MS) {
      setStatus("can't see your face. face the camera with good light.");
      setMoodText("");
    }
  } else if (calibrator.calibrating) {
    setStatus(`hold a relaxed face while it calibrates... ${Math.round(calibrator.progress(nowMs) * 100)}%`);
  }

  const faceVisible = faceFound && !calibrator.calibrating && !!strengths;
  if (teaching) teachTick(faceVisible ? deltas : null);
  const mood = faceVisible ? updateMood(dt, auTags, neutral, deltas) : null;
  const playing = !!challenge;
  challengeTick(mood ? mood.faceRanked : null, faceVisible ? lastGestures : [], faceVisible);
  if (!mood) return;
  if (!playing && mode === "free") updateReaction(mood.ranked.map(([t]) => t), now);
  renderDebug({ deltas, auTags, gestureTags: lastGestureTags, vector: mood.vector, ranked: mood.ranked, neutral, fer: lastFerScores, fps: fpsValue });
}

// Mixes this frame's signals into the smoothed moods and shows the result.
function updateMood(dt, auTags, neutral, deltas) {
  // The emotion model's 7 scores fill the same slot they fill on desktop.
  // Without the model, a synthetic neutral keeps the vector honest.
  const ferScores = lastFerScores ? lastFerScores : { neutral };
  // With a taught face, your model is mixed into what is read from the face.
  const prediction = personal ? predictFace(personal, deltas) : null;
  const vector = prediction
    ? applyPersonal(combine({ ferScores, auTags }), prediction, lastGestureTags)
    : combine({ ferScores, auTags, gestureTags: lastGestureTags });
  const face = faceOnlyVector(ferScores, auTags);
  const alpha = rateAdjustedAlpha(MOOD_SMOOTHING_ALPHA, dt, MOOD_SMOOTHING_REFERENCE_S);
  smoothed = smoothMoodVector(smoothed, vector, alpha);
  const ranked = topTags(smoothed, MOOD_TOP_LIMIT, MOOD_FLOOR);
  smoothedFace = smoothMoodVector(smoothedFace, prediction ? applyPersonal(face, prediction) : face, alpha);

  setMoodText(friendlyMood(ranked));
  const emotionNote = emotion.ready ? "  |  emotion model on" : emotion.failed ? "" : "  |  emotion model loading";
  setStatus(debugOn ? reactions.describeSource() + emotionNote : "");
  return { vector, ranked, faceRanked: topTags(smoothedFace, MOOD_TOP_LIMIT, MOOD_FLOOR) };
}

// Runs once per new camera frame. requestVideoFrameCallback is used where the
// browser has it; elsewhere animation frames are checked for a new video time.
function scheduleNext() {
  if (!running) return;
  if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
    frameHandle = { kind: "vfc", id: video.requestVideoFrameCallback(onVideoFrame) };
  } else {
    frameHandle = { kind: "raf", id: requestAnimationFrame(onAnimationFrame) };
  }
}

function onVideoFrame(nowMs) {
  if (!running) return;
  if (video.readyState >= 2) processFrame(nowMs);
  scheduleNext();
}

function onAnimationFrame(nowMs) {
  if (!running) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    processFrame(nowMs);
  }
  scheduleNext();
}

function cancelFrames() {
  if (!frameHandle) return;
  if (frameHandle.kind === "vfc" && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameHandle.id);
  if (frameHandle.kind === "raf") cancelAnimationFrame(frameHandle.id);
  frameHandle = null;
}

function setRunningUi(isRunning) {
  stage.classList.toggle("live", isRunning);
  recalBtn.disabled = !isRunning;
  teachBtn.disabled = !isRunning;
  if (stopBtn) stopBtn.disabled = !isRunning;
  startBtn.disabled = isRunning;
  startBtn.textContent = isRunning ? "Running" : "Start camera";
}

// Start camera and the daily Play button can both ask while a start is under
// way. They share it, so the camera and the frame loop are set up only once.
let starting = null;

function start() {
  if (running) return Promise.resolve();
  if (!starting) starting = startUp().finally(() => { starting = null; });
  return starting;
}

async function startUp() {
  startBtn.disabled = true;
  startBtn.textContent = "Starting...";
  document.body.classList.add("loading");
  // The emotion model loads alongside everything else and switches on when ready.
  emotion.load();
  try {
    announce("");
    setStatus("asking for camera permission");
    cameraEnded = false;
    const models = loadModels().then(() => null, (err) => err || new Error("model load failed"));
    await startCamera();
    const failed = await models;
    if (failed) throw Object.assign(failed instanceof Error ? failed : new Error(String(failed)), { stage: "models" });
    if (cameraEnded) {
      stopCamera();
      setRunningUi(false);
      setStatus(CAMERA_LOST);
      announce(CAMERA_LOST);
      return;
    }
    const overlay = el("overlay");
    if (overlay) {
      overlay.width = video.videoWidth || 640;
      overlay.height = video.videoHeight || 480;
      overlayCtx = overlay.getContext("2d");
    }
    calibrator.startCalibration();
    smoothed = {};
    smoothedFace = {};
    lastFrameAt = null;
    lastVideoTime = -1;
    lastFaceSeen = Date.now();
    missedFaceFrames = 0;
    lastFerScores = null;
    lastGestures = [];
    lastGestureTags = {};
    stabilizer.reset();
    camFrame.style.transform = "";
    reactions.warm(["neutral", "happy"]);
    running = true;
    setRunningUi(true);
    setStatus("hold a relaxed face while it calibrates...");
    scheduleNext();
  } catch (err) {
    stopCamera();
    setRunningUi(false);
    setStatus(friendlyError(err));
    announce(friendlyError(err));
    console.error(err);
  } finally {
    document.body.classList.remove("loading");
  }
}

function stop() {
  abortChallenge();
  endTeaching();
  running = false;
  cancelFrames();
  stopCamera();
  if (overlayCtx) overlayCtx.clearRect(0, 0, overlayCtx.canvas.width, overlayCtx.canvas.height);
  setRunningUi(false);
  setMoodText("");
  setStatus("camera off");
}

// Fills a box with an image, cropping to fit, for the share image.
function drawCover(ctx, source, sw, sh, dx, dy, dw, dh, mirror = false) {
  const scale = Math.max(dw / sw, dh / sh);
  const w = sw * scale, h = sh * scale;
  ctx.save();
  ctx.beginPath();
  ctx.rect(dx, dy, dw, dh);
  ctx.clip();
  if (mirror) {
    ctx.translate(dx + dw, dy);
    ctx.scale(-1, 1);
    ctx.drawImage(source, (dw - w) / 2, (dh - h) / 2, w, h);
  } else {
    ctx.drawImage(source, dx + (dw - w) / 2, dy + (dh - h) / 2, w, h);
  }
  ctx.restore();
}

// Sets ctx.font at the largest size from `size` down to `minSize`, in `step`
// px steps, that fits `text` in maxWidth. Returns that size.
function fitFont(ctx, text, weight, size, minSize, step, maxWidth) {
  ctx.font = `${weight} ${size}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  while (ctx.measureText(text).width > maxWidth && size > minSize) {
    size -= step;
    ctx.font = `${weight} ${size}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
  }
  return size;
}

function drawCaptionLine(ctx, text, cx, y, maxWidth, baseline) {
  if (!text) return;
  const size = fitFont(ctx, text, 800, 44, 18, 2, maxWidth);
  ctx.textAlign = "center";
  ctx.textBaseline = baseline;
  ctx.lineJoin = "round";
  ctx.lineWidth = Math.max(4, size / 7);
  ctx.strokeStyle = "#000";
  ctx.fillStyle = "#fff";
  ctx.strokeText(text, cx, y);
  ctx.fillText(text, cx, y);
}

// ---------------------------------------------------------------------------
// Daily challenge. The rules live in challenge.js; this part drives them with
// the live mood and shows the prompts, reactions and results.
// ---------------------------------------------------------------------------

const modeFreeBtn = el("mode-free");
const modeDailyBtn = el("mode-daily");
const dailyPanel = el("daily");
const dailyInfo = el("daily-info");
const dailyStartBtn = el("daily-start");
const skipBtn = el("skip");
const chOverlay = el("ch-overlay");
const chRound = el("ch-round");
const chBig = el("ch-big");
const chHint = el("ch-hint");
const chBars = el("ch-bars");
const chTime = el("ch-time");
const chHold = el("ch-hold");
const resultsPanel = el("results");
const shareTextBox = el("share-text");
const shareStatus = el("share-status");
const shareFace = el("share-face");

const PASS_LINES = ["nailed it!", "purrfect!", "textbook!", "too easy!", "the cat approves!"];
const SITE_URL = `${location.origin}/`;

function moodWord(tag) {
  if (tag === "neutral") return "calm";
  return MOOD_WORDS[tag] || tag.replace(/_/g, " ");
}

function setText(node, text) {
  if (node && node.textContent !== text) node.textContent = text;
}

function challengeDate() {
  return DATE_OVERRIDE || localDateString(new Date());
}

// Browser storage can be missing or blocked (private windows, strict
// settings). The challenge still works then, it just remembers nothing.
function loadStore() {
  try {
    return normalizeStore(JSON.parse(localStorage.getItem(STORE_KEY) || "null"));
  } catch (err) {
    return normalizeStore(null);
  }
}

function saveStore(store) {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(store));
  } catch (err) {
    console.warn("could not save the daily result:", err && err.message ? err.message : err);
  }
}

function renderDailyInfo() {
  const date = challengeDate();
  const store = loadStore();
  const parts = [`Daily #${dailyNumber(date)}`];
  if (PROMPT_OVERRIDE) parts.push("test prompts, practice only");
  const streak = currentStreak(store, date);
  if (streak) parts.push(`streak ${streak}`);
  if (store.best) parts.push(`best ${store.best.passes}/${store.best.total} · ${formatSeconds(store.best.totalMs)} s`);
  const done = isOfficialDone(store, date);
  if (done) parts.push(`today ${store.official.passes}/${store.official.total} · ${formatSeconds(store.official.totalMs)} s`);
  setText(dailyInfo, parts.join("  ·  "));
  setText(dailyStartBtn, done || PROMPT_OVERRIDE ? "Play again (practice)" : "Play today's challenge");
}

function setMode(next) {
  if (next === mode) return;
  if (challenge) abortChallenge();
  mode = next;
  modeFreeBtn.setAttribute("aria-pressed", String(mode === "free"));
  modeDailyBtn.setAttribute("aria-pressed", String(mode === "daily"));
  dailyPanel.classList.toggle("hidden", mode !== "daily");
  if (mode === "daily") renderDailyInfo();
  else {
    resultsPanel.classList.add("hidden");
    lastMoodKey = null;
    lastSwitch = 0;
  }
}

function showOverlay({ round = "", big = "", hint = "", counting = false, bars = false, phase = "", prompt = "" }) {
  chOverlay.classList.remove("hidden");
  chOverlay.classList.toggle("counting", counting);
  chOverlay.dataset.phase = phase;
  chOverlay.dataset.prompt = prompt;
  setText(chRound, round);
  // Screen readers hear the prompt and the result, not every countdown digit.
  const live = phase === "round" || phase === "result" ? "polite" : "off";
  if (chBig.getAttribute("aria-live") !== live) chBig.setAttribute("aria-live", live);
  setText(chBig, big);
  setText(chHint, hint);
  chBars.classList.toggle("hidden", !bars);
}

function hideOverlay() {
  chOverlay.classList.add("hidden");
  chOverlay.dataset.phase = "";
  chOverlay.dataset.prompt = "";
}

function roundLabel(c) {
  return `round ${c.index + 1} of ${c.prompts.length}`;
}

async function startDaily() {
  if (challenge) return;
  endTeaching();
  const date = challengeDate();
  const prompts = PROMPT_OVERRIDE || dailyPrompts(date);
  challenge = {
    date,
    number: dailyNumber(date),
    prompts,
    practice: !!PROMPT_OVERRIDE || isOfficialDone(loadStore(), date),
    index: 0,
    phase: "waiting",
    phaseStart: performance.now(),
    timer: null,
    rounds: [],
    lastPickTry: 0,
  };
  resultsPanel.classList.add("hidden");
  dailyStartBtn.disabled = true;
  skipBtn.classList.remove("hidden");
  // Reactions for every target, fetched now so each pass shows one at once.
  reactions.warm(prompts);
  if (!displayedEntry) placeholder.textContent = "your reactions show up here";
  showOverlay({ round: `Daily #${challenge.number}`, big: "get ready", hint: "hold a relaxed face first", phase: "waiting" });
  if (!running) {
    await start();
    if (!running) abortChallenge();
  } else if (!calibrator.calibrating) {
    beginCountdown(performance.now());
  }
}

function abortChallenge() {
  if (!challenge) return;
  challenge = null;
  hideOverlay();
  skipBtn.classList.add("hidden");
  dailyStartBtn.disabled = false;
  lastMoodKey = null;
  lastSwitch = 0;
}

function beginCountdown(now) {
  challenge.phase = "countdown";
  challenge.phaseStart = now;
}

function beginRound(now, faceRanked, gestures, faceVisible) {
  const c = challenge;
  c.phase = "round";
  c.phaseStart = now;
  c.timer = new RoundTimer(c.prompts[c.index]);
  c.timer.update(now, roundSignal(c.prompts[c.index], faceRanked, gestures), faceVisible);
}

// A small, mirrored still of the camera at the end of a round. It stays in the
// page and is used only if "include my face" is ticked for the share image.
function captureFace() {
  if (!video.videoWidth) return null;
  const canvas = document.createElement("canvas");
  canvas.width = 480;
  canvas.height = 540;
  drawCover(canvas.getContext("2d"), video, video.videoWidth, video.videoHeight, 0, 0, 480, 540, true);
  return canvas;
}

function roundMessage(r) {
  if (r.passed) return `${PASS_LINES[Math.floor(Math.random() * PASS_LINES.length)]} ${formatSeconds(r.ms)} s`;
  if (r.skipped) return "skipped, on to the next one";
  if (!r.detected) return "so close! hold it a little longer";
  return `close one! you looked ${moodWord(r.detected)} instead`;
}

function finishRound(outcome, now) {
  const c = challenge;
  const round = {
    ...outcome,
    mood: outcome.passed ? outcome.prompt : (outcome.detected || "neutral"),
    message: "",
    entry: null,
    caption: null,
    face: captureFace(),
  };
  round.message = roundMessage(round);
  c.rounds.push(round);
  c.phase = "result";
  c.phaseStart = now;
  c.lastPickTry = 0;
  // The previous round's reaction must not stand in for this one.
  swapSeq += 1;
  loadingSince = 0;
  displayedEntry = null;
  displayedCaption = null;
  reactionImg.classList.remove("visible");
  reactionImgNext.classList.remove("visible");
  hideClip();
  setText(capTop, "");
  setText(capBottom, "");
  if (attributionEl) attributionEl.textContent = "";
  placeholder.classList.remove("hidden");
  placeholder.textContent = "connecting for a real reaction...";
  showRoundReaction(round, now);
}

function showRoundReaction(round, now) {
  if (round.entry || now - challenge.lastPickTry < RETRY_PICK_MS) return;
  challenge.lastPickTry = now;
  const pick = reactions.pick([round.mood], currentEntry ? currentEntry.key : null);
  if (!pick) return;
  round.entry = pick;
  round.caption = captionFor(round.mood, currentCaption);
  currentEntry = pick;
  currentCaption = round.caption;
  swapReaction(pick, round.caption, () => {
    // Pick again while this round's result is still on screen.
    round.entry = null;
    if (challenge) challenge.lastPickTry = performance.now();
  });
}

// ---------------------------------------------------------------------------
// Teach my face. The model lives in personal.js; this part runs the lesson.
// ---------------------------------------------------------------------------

function loadFaceModel() {
  try {
    return readFaceModel(JSON.parse(localStorage.getItem(FACE_KEY) || "null"));
  } catch (err) {
    return null;
  }
}

function showTeachButtons() {
  teachBtn.textContent = teaching ? "Cancel" : personal ? "Teach again" : "Teach my face";
  forgetBtn.classList.toggle("hidden", !personal || !!teaching);
  recalBtn.classList.toggle("hidden", !!teaching);
}

function endTeaching() {
  if (!teaching) return;
  clearTimeout(teaching.closing);
  teaching = null;
  hideOverlay();
  dailyStartBtn.disabled = !!challenge;
  showTeachButtons();
}

function toggleTeaching() {
  if (teaching) { endTeaching(); return; }
  if (!running || challenge) return;
  teaching = { step: 0, since: performance.now(), samples: {}, done: false, closing: 0, lostAt: null };
  dailyStartBtn.disabled = true;
  showTeachButtons();
}

function forgetFace() {
  personal = null;
  try { localStorage.removeItem(FACE_KEY); } catch (err) { /* nothing was kept */ }
  showTeachButtons();
  setStatus("your taught face was removed");
}

function finishTeaching() {
  const { model, rejected } = trainFaceModel(teaching.samples);
  const names = rejected.map((label) => TEACH_STEPS.find((s) => s.label === label).text.toLowerCase());
  let message;
  if (model) {
    personal = model;
    try { localStorage.setItem(FACE_KEY, JSON.stringify(model)); } catch (err) { /* kept for this visit only */ }
    message = names.length
      ? `learned your face. ${names.join(", ")} looked too much like another, so not those.`
      : "learned your face!";
  } else {
    message = "those looked too alike. try again with bigger expressions.";
  }
  teaching.done = true;
  showOverlay({ big: model ? "😺" : "🙀", hint: message, phase: "teach" });
  announce(message);
  teaching.closing = setTimeout(endTeaching, 5000);
}

// deltas: this frame's blendshape changes, or null without a calibrated face.
function teachTick(deltas) {
  if (teaching.done) return;
  const now = performance.now();
  const step = TEACH_STEPS[teaching.step];
  const round = `learning your face, ${teaching.step + 1} of ${TEACH_STEPS.length}`;
  if (!deltas) {
    // A frame or two without a face is normal; only a real absence restarts.
    if (teaching.lostAt === null) teaching.lostAt = now;
    if (now - teaching.lostAt < TEACH_LOST_MS) return;
    teaching.since = now;       // start this face again once you are back
    showOverlay({ round, big: step.text, hint: "face the camera", phase: "teach" });
    return;
  }
  teaching.lostAt = null;
  const held = now - teaching.since - TEACH_READY_MS;
  if (held < 0) {
    showOverlay({ round, big: step.text, hint: `get ready... ${Math.ceil(-held / 1000)}`, phase: "teach" });
    return;
  }
  const samples = teaching.samples[step.label] || (teaching.samples[step.label] = []);
  samples.push({ ...deltas });
  showOverlay({ round, big: step.text, hint: "hold it", bars: true, phase: "teach" });
  chTime.style.width = `${Math.min(100, (held / TEACH_HOLD_MS) * 100)}%`;
  chHold.style.width = "0%";
  if (held < TEACH_HOLD_MS || samples.length < MIN_SAMPLES) return;
  teaching.step += 1;
  teaching.since = now;
  if (teaching.step === TEACH_STEPS.length) finishTeaching();
}
function challengeTick(faceRanked, gestures, faceVisible) {
  const c = challenge;
  if (!c) return;
  const now = performance.now();
  const prompt = c.prompts[c.index];
  const info = PROMPTS[prompt];

  if (c.phase === "waiting") {
    if (calibrator.calibrating || !faceVisible) return;
    beginCountdown(now);
  }

  if (c.phase === "countdown") {
    const left = COUNTDOWN_MS - (now - c.phaseStart);
    if (left > 0) {
      showOverlay({ round: roundLabel(c), big: String(Math.ceil(left / 1000)), hint: `next: ${info.text}`, counting: true, phase: "countdown", prompt });
      return;
    }
    beginRound(now, faceRanked, gestures, faceVisible);
  }

  if (c.phase === "round") {
    const outcome = c.timer.update(now, roundSignal(prompt, faceRanked, gestures), faceVisible);
    showOverlay({
      round: roundLabel(c),
      big: info.text,
      hint: calibrator.calibrating ? "recalibrating, hold a relaxed face"
        : c.timer.paused ? "paused, can't see your face" : info.hint,
      bars: true,
      phase: "round",
      prompt,
    });
    chTime.style.width = `${(c.timer.remainingMs / ROUND_LIMIT_MS) * 100}%`;
    chHold.style.width = `${c.timer.holdProgress * 100}%`;
    if (outcome) finishRound(outcome, now);
    return;
  }

  if (c.phase === "result") {
    const round = c.rounds[c.rounds.length - 1];
    showOverlay({ round: roundLabel(c), big: round.passed ? "😺" : "⬛", hint: round.message, phase: "result", prompt });
    showRoundReaction(round, now);
    if (now - c.phaseStart < RESULT_MS) return;
    c.index += 1;
    if (c.index < c.prompts.length) beginCountdown(now);
    else finishChallenge();
  }
}

function skipRound() {
  const c = challenge;
  if (!c || (c.phase !== "round" && c.phase !== "countdown")) return;
  const now = performance.now();
  if (c.phase === "countdown") beginRound(now, null, [], false);
  finishRound(c.timer.skip(), now);
}

function finishChallenge() {
  const c = challenge;
  const score = scoreRun(c.rounds);
  const result = {
    date: c.date,
    number: c.number,
    passes: score.passes,
    total: score.total,
    totalMs: Math.round(score.totalMs),
    marks: c.rounds.map((r) => r.passed),
    prompts: c.prompts,
  };
  const recorded = recordResult(loadStore(), result, { practice: c.practice });
  if (recorded.official) saveStore(recorded.store);
  lastRun = { ...result, practice: !recorded.official, rounds: c.rounds };
  challenge = null;
  hideOverlay();
  skipBtn.classList.add("hidden");
  dailyStartBtn.disabled = false;
  renderDailyInfo();
  renderResults(lastRun, recorded.store);
}

// store: the saved state after this run, even if the browser refused to keep it.
function renderResults(run, store) {
  const flawless = run.passes === run.total;
  setText(el("res-title"), `MemeCatz Daily #${run.number}${run.practice ? " (practice)" : ""}`);
  setText(el("res-score"), `${run.passes}/${run.total} · ${formatSeconds(run.totalMs)} s`);
  const streak = currentStreak(store, run.date);
  const note = run.practice
    ? "practice run, your first run of the day is the one that counts"
    : `${flawless ? "flawless! " : ""}streak ${streak} ${streak === 1 ? "day" : "days"}, see you tomorrow`;
  setText(el("res-note"), note);

  const list = el("res-rounds");
  list.textContent = "";
  for (const r of run.rounds) {
    const li = document.createElement("li");
    li.append(`${r.passed ? "😺" : "⬛"} ${PROMPTS[r.prompt].text} `);
    const detail = document.createElement("span");
    detail.className = "res-detail";
    detail.textContent = r.passed ? `${formatSeconds(r.ms)} s` : r.message;
    li.append(detail);
    list.append(li);
  }
  shareTextBox.value = shareText(run, SITE_URL);
  setText(shareStatus, "");
  resultsPanel.classList.remove("hidden");
}

// Phones get their own share menu; computers copy the text.
const CAN_SHARE = typeof navigator.share === "function" && matchMedia("(pointer: coarse)").matches;

async function copyShare() {
  const text = shareTextBox.value;
  if (CAN_SHARE) {
    try {
      await navigator.share({ text });
      return;
    } catch (err) {
      if (err && err.name === "AbortError") return;   // closed without sharing
    }
  }
  try {
    await navigator.clipboard.writeText(text);
    setText(shareStatus, "copied!");
  } catch (err) {
    shareTextBox.select();
    setText(shareStatus, "press Ctrl+C or Cmd+C to copy");
  }
}

function loadCorsImage(url) {
  return new Promise((resolve) => {
    const img = new Image();
    const timer = setTimeout(() => resolve(null), 8000);
    img.crossOrigin = "anonymous";
    img.onload = () => { clearTimeout(timer); resolve(img); };
    img.onerror = () => { clearTimeout(timer); resolve(null); };
    img.src = url;
  });
}

function drawText(ctx, text, x, y, size, color, weight = 700, align = "center", maxWidth = Infinity) {
  fitFont(ctx, text, weight, size, 12, 1, maxWidth);
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
}

// 1080x1080 PNG: score, the best round's reaction (only images whose host
// allows drawing them, so not The Cat API photos), and each round.
async function saveShareImage() {
  if (!lastRun) return;
  const run = lastRun;
  setText(shareStatus, "making your image...");
  const S = 1080;
  const canvas = document.createElement("canvas");
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#12131a";
  ctx.fillRect(0, 0, S, S);

  drawText(ctx, `MemeCatz Daily #${run.number}${run.practice ? " (practice)" : ""}`, S / 2, 80, 54, "#f2f3f7", 800);
  drawText(ctx, `${run.passes}/${run.total} · ${formatSeconds(run.totalMs)} s`, S / 2, 170, 84, "#78e08f", 800);

  // A still image only: pet mp4 clips are left out like hosts without CORS.
  const idx = bestRoundIndex(run.rounds, (r) => r.entry && r.entry.cors && r.entry.type !== "mp4");
  const img = idx >= 0 ? await loadCorsImage(run.rounds[idx].entry.url) : null;
  const withFace = shareFace.checked;
  const faceRound = idx >= 0 ? run.rounds[idx] : run.rounds[bestRoundIndex(run.rounds)];
  const face = withFace && faceRound ? faceRound.face : null;
  const top = 250, h = 540;
  const box = face ? { x: 550, w: 470 } : { x: 60, w: 960 };
  ctx.fillStyle = "#1c1e28";
  ctx.fillRect(60, top, 960, h);
  if (face) drawCover(ctx, face, face.width, face.height, 60, top, 470, h);
  if (img) {
    drawCover(ctx, img, img.naturalWidth, img.naturalHeight, box.x, top, box.w, h);
    const r = run.rounds[idx];
    if (r.caption) {
      drawCaptionLine(ctx, r.caption.top, box.x + box.w / 2, top + 16, box.w - 32, "top");
      drawCaptionLine(ctx, r.caption.bottom, box.x + box.w / 2, top + h - 16, box.w - 32, "bottom");
    }
    if (r.entry.attribution) drawText(ctx, r.entry.attribution, box.x + box.w - 12, top + h + 24, 22, "#9aa0b4", 600, "right");
  } else {
    drawText(ctx, "no reaction image could be saved this time", box.x + box.w / 2, top + h / 2, 26, "#9aa0b4", 500);
  }

  const n = run.rounds.length;
  const tileW = 180, gap = (960 - n * tileW) / Math.max(1, n - 1);
  run.rounds.forEach((r, i) => {
    const x = 60 + i * (tileW + gap);
    const y = 840;
    ctx.fillStyle = r.passed ? "#78e08f" : "#2e3142";
    ctx.fillRect(x, y, tileW, 140);
    const color = r.passed ? "#0f1a12" : "#f2f3f7";
    drawText(ctx, PROMPTS[r.prompt].text, x + tileW / 2, y + 48, 26, color, 700, "center", tileW - 16);
    drawText(ctx, r.passed ? `${formatSeconds(r.ms)} s` : r.skipped ? "skipped" : "missed", x + tileW / 2, y + 96, 30, color, 800);
  });
  drawText(ctx, SITE_URL.replace(/^https?:\/\//, "").replace(/\/$/, ""), S / 2, 1035, 26, "#9aa0b4", 500);

  try {
    canvas.toBlob((blob) => {
      if (!blob) { setText(shareStatus, "could not make the image"); return; }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `memecatz-daily-${run.number}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      setText(shareStatus, "image saved");
    }, "image/png");
  } catch (err) {
    console.warn("share image failed:", err.message);
    setText(shareStatus, "could not make the image");
  }
}

modeFreeBtn.addEventListener("click", () => setMode("free"));
modeDailyBtn.addEventListener("click", () => setMode("daily"));
dailyStartBtn.addEventListener("click", startDaily);
skipBtn.addEventListener("click", skipRound);
el("copy-share").addEventListener("click", copyShare);
if (CAN_SHARE) el("copy-share").textContent = "Share result";
el("save-share").addEventListener("click", saveShareImage);

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

setSensitivity(DEFAULT_SENSITIVITY);
if (debugOn && debugPanel) debugPanel.classList.remove("hidden");

teachBtn.addEventListener("click", toggleTeaching);
forgetBtn.addEventListener("click", forgetFace);
showTeachButtons();

el("res-close").addEventListener("click", () => resultsPanel.classList.add("hidden"));

function recalibrate() {
  if (!running) return;
  endTeaching();
  calibrator.startCalibration();
  smoothed = {};
  smoothedFace = {};
  setStatus("recalibrating, hold a relaxed face");
}

startBtn.addEventListener("click", start);
if (stopBtn) stopBtn.addEventListener("click", stop);
recalBtn.addEventListener("click", recalibrate);

// Keyboard shortcut: c recalibrates. Ignored while typing in a field or using
// a menu.
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  const tag = e.target && e.target.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.key.toLowerCase() === "c") recalibrate();   // also with Caps Lock on
});

if (animalSel)
  animalSel.addEventListener("change", () => {
    reactions.setAnimal(animalSel.value);
    reactions.warm(challenge ? challenge.prompts : ["neutral", "happy"]);
    lastMoodKey = null;
    lastRotate = 0;
  });

// A page left open past midnight shows the new day when you come back to it.
function refreshDaily() {
  if (mode === "daily" && !challenge && !document.hidden) renderDailyInfo();
}
document.addEventListener("visibilitychange", refreshDaily);
setInterval(refreshDaily, 60000);

if (document.readyState === "complete") setTimeout(preload, 300);
else window.addEventListener("load", () => setTimeout(preload, 300));

// Free the camera if the tab is closed or navigated away.
window.addEventListener("pagehide", () => { if (running) stop(); });
