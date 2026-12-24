"""
Measures how often the emotion model names the right expression, using the
app's own code, so a change can be shown to help before it ships.

  python dev/emotion_accuracy.py photos.parquet [how many]

The file holds labelled face photos with the columns "image" and "label"
(0 angry, 1 disgust, 2 fear, 3 happy, 4 sad, 5 surprise, 6 neutral), as in the
FER2013 test sets on Hugging Face. Such photos are not part of this project:
keep them out of the repository. Needs pyarrow besides the desktop
requirements. Each photo is also tried with the head tilted and in dim light.
"""

import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CONDITIONS = (("good light", 0, 1.0), ("tilted 15", 15, 1.0), ("tilted 30", 30, 1.0),
              ("dim", 0, 0.3), ("dim, tilted 20", 20, 0.3))


def start():
    global analyzer, detector
    from vision import EmotionDetector, FaceAnalyzer
    analyzer, detector = FaceAnalyzer(max_faces=1), EmotionDetector()


def frame_of(data, tilt, light):
    face = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    edge = int(face[-2:].mean())
    frame = np.full((480, 640), edge, np.uint8)
    frame[90:390, 170:470] = cv2.resize(face, (300, 300), interpolation=cv2.INTER_CUBIC)
    if tilt:
        turn = cv2.getRotationMatrix2D((320, 240), tilt, 1)
        frame = cv2.warpAffine(frame, turn, (640, 480), borderValue=edge)
    if light < 1:   # a dark room also means a grainy picture
        grain = np.random.RandomState(len(data)).normal(0, 4, frame.shape)
        frame = np.clip(frame * light + grain, 0, 255).astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def judge(task):
    data, label, tilt, light = task
    from vision import EMOTION_LABELS
    frame = frame_of(data, tilt, light)
    face = analyzer.analyze(frame)
    if not face:
        return None
    return detector.detect(frame, face["landmarks"], face["box"])["emotion"] == EMOTION_LABELS[label]


def main():
    import pyarrow.parquet as parquet
    rows = parquet.read_table(sys.argv[1]).to_pylist()[:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    with Pool(max(1, (os.cpu_count() or 2) - 2), start) as pool:
        for name, tilt, light in CONDITIONS:
            tasks = [(r["image"]["bytes"], r["label"], tilt if i % 2 else -tilt, light) for i, r in enumerate(rows)]
            seen = [ok for ok in pool.map(judge, tasks, chunksize=20) if ok is not None]
            print(f"{name:15s} right {np.mean(seen):.1%} of {len(seen)} faces ({len(rows) - len(seen)} not found)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main()
