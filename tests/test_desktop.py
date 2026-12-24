"""
Desktop checks that need the installed requirements but no webcam, network,
or model download. Run with: python tests/test_desktop.py
"""

import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import captions  # noqa: E402
from reactions import decode_animation, render, render_frames, GIPHY_MAX_FRAMES  # noqa: E402


def _gif(frame_count, duration_ms):
    frames = [Image.new("RGB", (40, 30), (i * 7 % 256, 80, 160)) for i in range(frame_count)]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return buf.getvalue()


def test_decode_animation_keeps_timing():
    frames, durations = decode_animation(_gif(10, 50))
    assert len(frames) == 10
    assert frames[0].shape == (30, 40, 3)
    assert abs(sum(durations) - 0.5) < 1e-6


def test_long_animation_is_thinned_without_changing_speed():
    frames, durations = decode_animation(_gif(GIPHY_MAX_FRAMES * 2, 40))
    assert len(frames) == GIPHY_MAX_FRAMES
    assert abs(sum(durations) - GIPHY_MAX_FRAMES * 2 * 0.04) < 1e-6


def test_zero_duration_frames_get_a_sane_default():
    _, durations = decode_animation(_gif(4, 0))
    assert all(d >= 0.02 for d in durations)


def test_render_shapes():
    still = render(np.zeros((100, 120, 3), np.uint8), {"top": "TOP", "bottom": "BOTTOM"}, 640, 480)
    assert still.shape == (480, 640, 3) and still.dtype == np.uint8
    frames = render_frames([np.zeros((50, 50, 3), np.uint8)] * 3, {"top": "A", "bottom": ""}, 640, 480,
                           attribution="Powered By GIPHY")
    assert len(frames) == 3 and frames[0].shape == (480, 640, 3)
    assert frames[0].max() > 200, "caption text is drawn"


def test_placeholder_when_no_image():
    panel = render(None, {"top": "WAIT", "bottom": ""}, 640, 480, placeholder_text="connecting...")
    assert panel.shape == (480, 640, 3)


def test_animation_frame_timing():
    from app import current_animation_frame
    panels = ["p0", "p1", "p2"]
    durations = [0.1, 0.2, 0.3]
    assert current_animation_frame(panels, durations, 0.0, 0.05) == "p0"
    assert current_animation_frame(panels, durations, 0.0, 0.15) == "p1"
    assert current_animation_frame(panels, durations, 0.0, 0.45) == "p2"
    assert current_animation_frame(panels, durations, 0.0, 0.65) == "p0"  # loops
    assert current_animation_frame(["only"], [0.0], 0.0, 9.0) == "only"


def test_static_caption_avoids_immediate_repeat():
    for mood, bank in captions.STATIC_CAPTIONS.items():
        assert len(bank) >= 2, mood
        previous = None
        for _ in range(30):
            caption = captions._static_caption(mood)
            pair = (caption["top"], caption["bottom"])
            assert pair != previous, mood
            previous = pair


def _fake_vision(replies):
    """A VisionMoodAnalyzer whose API calls return the given replies in order."""
    import threading
    analyzer = captions.VisionMoodAnalyzer(api_key="test-key")
    assert analyzer.enabled and analyzer.client is not None
    assert analyzer.client.timeout == captions.OPENAI_TIMEOUT_SECONDS
    assert analyzer.client.max_retries == captions.OPENAI_MAX_RETRIES
    queue = list(replies)
    done = threading.Event()

    def call(prompt, image_b64):
        reply = queue.pop(0)
        done.set()
        return reply

    analyzer._call_api = call
    return analyzer, done


def _vision_step(analyzer, done):
    import time
    done.clear()
    analyzer._last_call_time = 0.0
    analyzer.analyze(np.full((60, 60, 3), 128, np.uint8))
    assert done.wait(2)
    for _ in range(100):
        if not analyzer._busy:
            break
        time.sleep(0.01)
    return analyzer.analyze(None)


def test_vision_tags_clear_on_neutral_answer():
    analyzer, done = _fake_vision(['{"tags": ["smug"]}', '{"tags": []}'])
    assert _vision_step(analyzer, done) == {"smug": 1.0}
    assert _vision_step(analyzer, done) == {}, "a neutral answer must clear old tags"


def test_vision_keeps_tags_on_unreadable_reply_then_expires():
    analyzer, done = _fake_vision(['{"tags": ["chill"]}', "sorry, I can't"])
    assert _vision_step(analyzer, done) == {"chill": 1.0}
    assert _vision_step(analyzer, done) == {"chill": 1.0}
    analyzer._last_tags_time -= captions.VISION_TAG_MAX_AGE_SECONDS + 1
    assert analyzer.analyze(None) == {}, "old tags expire"


def test_vision_call_does_not_block():
    import threading
    import time
    analyzer = captions.VisionMoodAnalyzer(api_key="test-key")
    release = threading.Event()
    analyzer._call_api = lambda prompt, image: (release.wait(5), '{"tags": ["happy"]}')[1]
    start = time.time()
    analyzer.analyze(np.full((60, 60, 3), 128, np.uint8))
    assert time.time() - start < 0.5, "analyze returned without waiting for the API"
    release.set()


def test_damaged_profiles_file_is_skipped_not_fatal():
    import json
    import tempfile
    import identity
    with tempfile.TemporaryDirectory() as folder:
        good = {"name": "guest_1", "encoding": [0.0] * 128, "engine": "blendshapes", "baseline": {}}
        with open(os.path.join(folder, "profiles.json"), "w") as handle:
            json.dump([good, {"name": "broken"}, "junk", {"encoding": [1] * 128}], handle)
        manager = identity.FaceIdentityManager.__new__(identity.FaceIdentityManager)
        manager.available = True
        manager.profiles_dir = folder
        manager.profiles_path = os.path.join(folder, "profiles.json")
        manager.profiles = []
        manager._load()
        assert [p["name"] for p in manager.profiles] == ["guest_1"]
        with open(manager.profiles_path, "w") as handle:
            handle.write('{"not": "a list"}')
        manager._load()
        assert manager.profiles == []


def test_giphy_rotates_phrases_with_depth_limits():
    import tempfile
    import reactions
    calls = []

    class Reply:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"data": [{"id": f"g{len(calls)}x{i}", "images": {"fixed_height": {"url": "https://media.giphy.com/x.gif"}}}
                             for i in range(3)]}

    def fake_get(url, params=None, **kwargs):
        calls.append(dict(params or {}))
        return Reply()

    real_get = reactions.requests.get
    reactions.requests.get = fake_get
    try:
        with tempfile.TemporaryDirectory() as folder:
            dataset = reactions.AnimalReactionDataset(folder, animal="dog", giphy_api_key="test-key")
            phrases = reactions.queries_for_mood("annoyed", "dog")
            for _ in range(len(phrases) + 1):
                dataset._giphy_entries["annoyed"] = []
                assert dataset.get_for_mood("annoyed")
    finally:
        reactions.requests.get = real_get
    expected = list(phrases) + [phrases[0]]
    assert [(c["q"], c["limit"]) for c in calls] == expected
    assert all(c["offset"] == 0 for c in calls)


def _pet_library_folder(folder):
    """A pet folder with one animated WebP and one mp4, made from plain test frames."""
    import cv2
    os.makedirs(os.path.join(folder, "dog"))
    frames = [Image.new("RGB", (48, 32), (i * 40, 90, 150)) for i in range(4)]
    frames[0].save(os.path.join(folder, "dog", "stop-1.webp"), format="WEBP", save_all=True,
                   append_images=frames[1:], duration=100, loop=0)
    writer = cv2.VideoWriter(os.path.join(folder, "dog", "stop-2.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (48, 32))
    for i in range(30):
        writer.write(np.full((32, 48, 3), i * 8, dtype=np.uint8))
    writer.release()
    item = {"credit": "Mochi, filmed by the owner", "permission": "owner"}
    return {"dog": {
        "stop": [dict(item, file="dog/stop-1.webp", type="webp"), dict(item, file="dog/stop-2.mp4", type="mp4")],
        "sad": [dict(item, file="dog/missing.webp", type="webp")],
    }}


def test_pet_library_comes_first_then_giphy():
    import tempfile
    import reactions
    with tempfile.TemporaryDirectory() as folder:
        pets = os.path.join(folder, "pets")
        library = _pet_library_folder(pets)
        real_dir = reactions.PET_LIBRARY_DIR
        reactions.PET_LIBRARY_DIR = pets
        try:
            source = reactions.ReactionSource(os.path.join(folder, "cache"), animal="dog")
            source.pet_library = library
            giphy_moods = []
            source.dataset.take_for_mood = lambda mood, exclude_key=None: giphy_moods.append(mood)
            source.dataset.get_general = lambda: []
            first, second, third = source.pick(["stop"]), source.pick(["stop"]), source.pick(["stop"], exclude_key="pet:dog/stop-1.webp")
            missing = source.pick(["sad"])
        finally:
            reactions.PET_LIBRARY_DIR = real_dir
    assert [first["key"], second["key"], third["key"]] == ["pet:dog/stop-1.webp", "pet:dog/stop-2.mp4", "pet:dog/stop-2.mp4"]
    assert first["source"] == "pet_library" and first["attribution"] == "Pet clip: Mochi, filmed by the owner"
    assert len(first["frames"]) == 4 and abs(sum(first["durations"]) - 0.4) < 1e-6
    assert second["frames"] and len(second["frames"]) <= GIPHY_MAX_FRAMES and abs(sum(second["durations"]) - 1.5) < 1e-6
    assert giphy_moods == ["sad"], "only the mood whose library file is missing asks Giphy"
    assert missing["key"] == "pet:dog/stop-1.webp" or missing["key"] == "pet:dog/stop-2.mp4", "with nothing else, any clip"


def _pet_clips():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dev"))
    import pet_clips
    return pet_clips


def test_checked_in_pet_library_passes_clip_checks():
    import reactions
    pet_clips = _pet_clips()
    library = reactions.load_pet_library()
    assert sorted(library["cat"]) == ["approval", "stop"]
    assert sorted(library["dog"]) == ["approval", "sad", "stop", "suspicious"]
    rows = []
    for animal in ("cat", "dog"):
        for mood, items in library[animal].items():
            assert len(reactions.library_entries(library, mood, animal)) == len(items), f"{animal} {mood} has a malformed item"
    for animal, mood, entry in pet_clips.library_clips(library):
        info = pet_clips.measure(entry)
        assert not pet_clips.problems(entry, info), pet_clips.problems(entry, info)
        assert reactions.load_pet_media(entry)[0], f"{entry['file']} does not play"
        rows.append((animal, mood, entry, info))
    with Image.open(pet_clips.PREVIEW_PATH) as preview:
        shown = preview.text.get("clips")
    assert shown == pet_clips.clip_list(rows), "docs/pet_library_preview.png is stale: run python dev/pet_clips.py --preview"


def test_clip_checks_catch_bad_clips():
    import tempfile
    import reactions
    pet_clips = _pet_clips()

    def webp(folder, name, size, count, ms, loop):
        frames = [Image.new("RGB", size, (i * 9 % 256, 60, 120)) for i in range(count)]
        frames[0].save(os.path.join(folder, name), format="WEBP", save_all=True, append_images=frames[1:], duration=ms, loop=loop)
        return {"file": name, "type": "webp", "key": f"pet:{name}", "credit": "x", "permission": "owner"}

    with tempfile.TemporaryDirectory() as folder:
        real_dir = reactions.PET_LIBRARY_DIR
        reactions.PET_LIBRARY_DIR = folder
        try:
            good = webp(folder, "good.webp", (480, 270), 45, 67, 0)
            assert pet_clips.problems(good, pet_clips.measure(good)) == []
            cases = {
                "wide.webp": ((1280, 720), 45, 67, 0, "width 1280"),
                "short.webp": ((480, 270), 10, 67, 0, " s long"),
                "slow.webp": ((480, 270), 12, 250, 0, " fps"),
                "once.webp": ((480, 270), 45, 67, 1, "loop count 1"),
            }
            for name, (size, count, ms, loop, expected) in cases.items():
                entry = webp(folder, name, size, count, ms, loop)
                found = pet_clips.problems(entry, pet_clips.measure(entry))
                assert any(expected in p for p in found), (name, found)
        finally:
            reactions.PET_LIBRARY_DIR = real_dir


def test_snapshots_and_photos_work_in_non_english_folders():
    import tempfile
    import app
    import reactions
    frame = np.full((20, 30, 3), 200, dtype=np.uint8)
    real_dir = app.SNAPSHOTS_DIR
    with tempfile.TemporaryDirectory() as folder:
        app.SNAPSHOTS_DIR = os.path.join(folder, "Jos\u00e9 \u732b")
        try:
            first, second = app.save_snapshot(frame), app.save_snapshot(frame)
            assert first and second and first != second, "a second snapshot must not overwrite the first"
            assert reactions.read_image(first).shape == frame.shape
            blocker = os.path.join(folder, "file")
            open(blocker, "w").close()
            app.SNAPSHOTS_DIR = os.path.join(blocker, "inside")
            assert app.save_snapshot(frame) is None, "a failed save is reported, not claimed"
        finally:
            app.SNAPSHOTS_DIR = real_dir
        assert reactions.read_image(os.path.join(folder, "missing.png")) is None
        assert reactions.read_image(blocker) is None


def test_dim_faces_get_their_contrast_back_and_others_are_untouched():
    from vision import gray_range, to_model_input
    ramp = np.tile(np.linspace(0, 255, 64), (64, 1))
    bright, dim = ramp.astype(np.uint8), (ramp * 0.25 + 10).astype(np.uint8)
    assert np.allclose(to_model_input(bright), (bright / 255.0 - 0.5) * 2, atol=1e-6)
    assert gray_range(dim)[1] - gray_range(dim)[0] < 70
    fixed = to_model_input(dim)
    assert fixed.min() < -0.95 and fixed.max() > 0.95
    assert np.abs(to_model_input(np.full((64, 64), 90, np.uint8))).max() <= 1, "a flat patch stays in range"


def test_tilted_heads_are_turned_level():
    import cv2
    from vision import LEFT_EYE, RIGHT_EYE, face_pose, pose_transform
    for degrees in (-40, 0, 25):
        t = np.radians(degrees)
        turn = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        points = np.tile([[300.0, 200.0]], (478, 1))
        level = {RIGHT_EYE: (-50, -20), LEFT_EYE: (50, -20), 0: (0, 80), 1: (0, -60)}
        for index, offset in level.items():
            points[index] = [300, 200] + turn @ np.array(offset, dtype=float)
        used = [points[0], points[1]] + [points[RIGHT_EYE]] * 262 + [points[LEFT_EYE]] * 214
        used[RIGHT_EYE], used[LEFT_EYE] = points[RIGHT_EYE], points[LEFT_EYE]
        matrix = pose_transform(face_pose([tuple(p) for p in used]))
        right, left = (matrix @ np.append(points[i], 1) for i in (RIGHT_EYE, LEFT_EYE))
        assert abs(right[1] - left[1]) < 1e-6 and left[0] > right[0], f"eyes level at {degrees}"
        assert cv2.warpAffine(np.zeros((480, 640), np.uint8), matrix, (64, 64)).shape == (64, 64)


def test_quitting_waits_for_the_worker_before_closing_models():
    import threading
    import time
    import app
    events = []

    class Model:
        def close(self):
            events.append("closed")

    def work(seconds):
        time.sleep(seconds)
        events.append("done")

    worker = threading.Thread(target=work, args=(0.2,), daemon=True)
    worker.start()
    assert app.stop_worker(worker, Model(), Model()) is True
    assert events == ["done", "closed", "closed"]
    stuck = threading.Thread(target=work, args=(1.0,), daemon=True)
    stuck.start()
    assert app.stop_worker(stuck, Model(), timeout=0.05) is False
    assert events == ["done", "closed", "closed"], "a model in use is not closed"


def test_last_resort_needs_a_clip():
    import tempfile
    import reactions
    with tempfile.TemporaryDirectory() as folder:
        source = reactions.ReactionSource(folder, animal="cat")
        source.pet_library = None
        source.dataset.take_for_mood = lambda mood, exclude_key=None: None
        source.dataset.get_general = lambda: []
        assert source.pick(["happy"])["source"] == "unavailable"


def test_models_come_from_the_bundled_copy():
    import tempfile
    import vision

    def no_network(*args, **kwargs):
        raise AssertionError("downloaded a file that ships with the code")

    real_get = vision.requests.get
    vision.requests.get = no_network
    try:
        with tempfile.TemporaryDirectory() as folder:
            for name in ("face_landmarker.task", "hand_landmarker.task"):
                path = os.path.join(folder, "cache", name)
                assert vision.ensure_model(path, "https://example.invalid/")
                assert os.path.getsize(path) == os.path.getsize(os.path.join(vision.BUNDLED_MODELS_DIR, name))
    finally:
        vision.requests.get = real_get


def test_launcher_updates_only_a_clean_main():
    import shutil
    import subprocess
    import tempfile
    import run
    if not shutil.which("git"):
        return
    with tempfile.TemporaryDirectory() as folder:
        origin, copy = os.path.join(folder, "origin"), os.path.join(folder, "copy")

        def git(where, *args):
            subprocess.run(["git", "-C", where, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                            "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

        def release(text):
            with open(os.path.join(origin, "file.txt"), "w") as handle:
                handle.write(text)
            git(origin, "add", "-A")
            git(origin, "commit", "-m", text)

        def content():
            with open(os.path.join(copy, "file.txt")) as handle:
                return handle.read()

        os.makedirs(origin)
        git(origin, "init", "-b", "main")
        release("one")
        subprocess.run(["git", "clone", "-q", origin, copy], check=True, capture_output=True)
        real_base = run.BASE_DIR
        run.BASE_DIR = copy
        try:
            assert run.update_from_git() is False, "nothing new"
            release("two")
            assert run.update_from_git() is True and content() == "two"
            release("three")
            with open(os.path.join(copy, "file.txt"), "w") as handle:
                handle.write("my edit")
            assert run.update_from_git() is False and content() == "my edit", "edits are left alone"
            git(copy, "checkout", "--", "file.txt")
            git(copy, "checkout", "-q", "-b", "mine")
            assert run.update_from_git() is False and content() == "two", "other branches are left alone"
            git(copy, "checkout", "-q", "main")
            shutil.rmtree(origin)
            assert run.update_from_git() is False and content() == "two", "offline is fine"
            run.BASE_DIR = folder
            assert run.update_from_git() is False, "a ZIP download has no .git"
        finally:
            run.BASE_DIR = real_base


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print("\nALL DESKTOP TESTS PASSED")


if __name__ == "__main__":
    main()
