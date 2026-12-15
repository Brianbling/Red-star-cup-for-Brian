"""媒体识别（图片/视频）单元测试：校验、并发互斥、任务结果与历史写入。

使用 stub 模型/采集器，不加载真实权重、不访问网络；媒体任务在临时 SQLite 路径下运行
（storage 模块在导入时初始化 DB）。
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["RS_DB_PATH"] = str(Path(_TMP_DIR.name) / "test_media.db")

from backend import media  # noqa: E402


class _RecordingStore:
    def __init__(self, fail: bool = False):
        self.calls: list[dict] = []
        self.fail = fail

    def add_history(self, user_id, kind, words, refined, conf, ts):
        if self.fail:
            raise RuntimeError("db failure")
        record = {
            "user_id": user_id,
            "kind": kind,
            "words": list(words),
            "refined": refined,
            "conf": conf,
            "ts": ts,
        }
        self.calls.append(record)
        return {"id": len(self.calls), **record}


class _CaptureStub:
    def __init__(
        self,
        frames=None,
        fps: float = 10.0,
        frame_count: int | None = None,
        opened: bool = True,
    ):
        self._frames = list(frames or [])
        self._fps = fps
        self._frame_count = len(self._frames) if frame_count is None else frame_count
        self._opened = opened
        self._idx = 0
        self.released = False

    def isOpened(self):
        return self._opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self._frame_count
        return 0.0

    def read(self):
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx]
        self._idx += 1
        return True, frame

    def release(self):
        self.released = True


def _frames(n: int):
    return [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(n)]


def _wait_job(job_id: str, user_id: int, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = media.get_job(job_id, user_id)
        if last and last["status"] in ("done", "error") and not media.is_busy():
            return last
        time.sleep(0.01)
    raise AssertionError(f"任务未在 {timeout}s 内完成: {last}")


class _SentencePipe:
    def __init__(self, by_call=None, tail=None, fail=False):
        self.by_call = dict(by_call or {})
        self.tail = tail
        self.fail = fail
        self.calls = 0
        self.warmups = 0
        self.feeds = []
        self.flushed = False

    def warmup(self):
        self.warmups += 1

    def feed(self, frame, refine=None, api_key=None):
        self.feeds.append((refine, api_key))
        if self.fail:
            raise RuntimeError("boom")
        idx = self.calls
        self.calls += 1
        return self.by_call.get(idx)

    def flush(self, refine=None, api_key=None):
        self.flushed = True
        return self.tail


class _BlockingSentencePipe(_SentencePipe):
    def __init__(self):
        super().__init__(
            by_call={
                0: {"words": ["你好"], "refined": "你好"},
                10: {"words": ["谢谢"], "refined": ""},
            },
            tail={"words": ["再见"], "refined": ""},
        )
        self.started = threading.Event()
        self.release = threading.Event()

    def feed(self, frame, refine=None, api_key=None):
        if self.calls == 0:
            self.started.set()
            self.release.wait(5)
        return super().feed(frame, refine=refine, api_key=api_key)


class _SequenceYolo:
    def __init__(self, sequence):
        self.sequence = list(sequence)
        self.calls = 0

    def infer(self, frame):
        item = self.sequence[self.calls] if self.calls < len(self.sequence) else (None, None)
        self.calls += 1
        return item


class _ImageYolo:
    def __init__(self, word=None, conf=None, fail=False):
        self.word = word
        self.conf = conf
        self.fail = fail
        self.calls = 0

    def predict_once(self, frame):
        self.calls += 1
        if self.fail:
            raise RuntimeError("infer failed")
        return self.word, self.conf


def _png_bytes() -> bytes:
    ok, buf = cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


class ValidationTest(unittest.TestCase):
    def test_image_type_and_size(self):
        media.validate_image_meta("a.jpg", "image/jpeg")
        media.validate_image_meta("a.bin", "image/jpeg; charset=binary")
        media.validate_image_meta("a.png", "application/octet-stream")
        media.validate_image_meta("a.webp", None)
        with self.assertRaises(media.MediaError) as ctx:
            media.validate_image_meta("a.gif", "image/gif")
        self.assertEqual(ctx.exception.status_code, 415)
        self.assertIn("图片", ctx.exception.detail)
        media.validate_image_meta("a.jpg", "image/jpeg", media.MAX_IMAGE_BYTES)
        with self.assertRaises(media.MediaError) as ctx:
            media.validate_image_meta("a.jpg", "image/jpeg", media.MAX_IMAGE_BYTES + 1)
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertIn("10MB", ctx.exception.detail)

    def test_video_type_and_size(self):
        media.validate_video_meta("a.mp4", "video/mp4")
        media.validate_video_meta("a.bin", "video/webm")
        media.validate_video_meta("a.mov", "application/octet-stream")
        with self.assertRaises(media.MediaError) as ctx:
            media.validate_video_meta("a.png", "image/png")
        self.assertEqual(ctx.exception.status_code, 415)
        self.assertIn("视频", ctx.exception.detail)
        with self.assertRaises(media.MediaError) as ctx:
            media.validate_video_meta("a.mp4", "video/mp4", media.MAX_VIDEO_BYTES + 1)
        self.assertEqual(ctx.exception.status_code, 413)
        self.assertIn("100MB", ctx.exception.detail)

    def test_probe_video_duration_limit(self):
        with mock.patch.object(
            media.cv2, "VideoCapture", return_value=_CaptureStub(fps=10.0, frame_count=310)
        ):
            with self.assertRaises(media.MediaError) as ctx:
                media.probe_video("too-long.mp4")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("30 秒", ctx.exception.detail)

    def test_probe_video_metadata_missing_is_allowed(self):
        with mock.patch.object(
            media.cv2, "VideoCapture", return_value=_CaptureStub(fps=0.0, frame_count=0)
        ):
            info = media.probe_video("unknown.mp4")
        self.assertEqual(info["duration"], 0.0)
        self.assertEqual(info["frame_count"], 0)
        self.assertEqual(info["fps"], 0.0)

    def test_probe_video_rejects_unreadable_file(self):
        with mock.patch.object(
            media.cv2, "VideoCapture", return_value=_CaptureStub(opened=False)
        ):
            with self.assertRaises(media.MediaError) as ctx:
                media.probe_video("bad.mp4")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_probe_video_accepts_within_limit(self):
        with mock.patch.object(
            media.cv2, "VideoCapture", return_value=_CaptureStub(fps=10.0, frame_count=300)
        ):
            info = media.probe_video("ok.mp4")
        self.assertAlmostEqual(info["duration"], 30.0)


class ImageRecognitionTest(unittest.TestCase):
    def test_recognized_word_writes_history(self):
        store = _RecordingStore()
        yolo = _ImageYolo("谢谢", 0.93)
        before = int(time.time() * 1000)
        result = media.recognize_image(_png_bytes(), 7, yolo, store=store)
        after = int(time.time() * 1000)
        self.assertEqual(
            result,
            {"ok": True, "word": "谢谢", "conf": 0.93, "message": "", "saved": True},
        )
        self.assertEqual(yolo.calls, 1)
        self.assertEqual(len(store.calls), 1)
        call = store.calls[0]
        self.assertEqual(call["user_id"], 7)
        self.assertEqual(call["kind"], "static")
        self.assertEqual(call["words"], ["谢谢"])
        self.assertEqual(call["refined"], "")
        self.assertEqual(call["conf"], 0.93)
        self.assertTrue(before <= call["ts"] <= after)

    def test_no_word_does_not_write_history(self):
        store = _RecordingStore()
        result = media.recognize_image(_png_bytes(), 7, _ImageYolo(), store=store)
        self.assertEqual(result["word"], None)
        self.assertEqual(result["conf"], None)
        self.assertEqual(result["message"], "未识别到明确手势")
        self.assertFalse(result["saved"])
        self.assertEqual(store.calls, [])

    def test_history_failure_keeps_response_and_saved_false(self):
        result = media.recognize_image(
            _png_bytes(), 7, _ImageYolo("你好", 0.88), store=_RecordingStore(fail=True)
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["word"], "你好")
        self.assertEqual(result["message"], "")
        self.assertFalse(result["saved"])

    def test_decode_failure_returns_chinese_error(self):
        yolo = _ImageYolo("谢谢", 0.9)
        with self.assertRaises(media.MediaError) as ctx:
            media.recognize_image(b"not an image", 7, yolo, store=_RecordingStore())
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("解码失败", ctx.exception.detail)
        self.assertEqual(yolo.calls, 0)


class SlotTest(unittest.TestCase):
    def test_slot_is_exclusive(self):
        self.assertFalse(media.is_busy())
        self.assertTrue(media.try_acquire_slot())
        try:
            self.assertTrue(media.is_busy())
            self.assertFalse(media.try_acquire_slot())
        finally:
            media.release_slot()
        self.assertFalse(media.is_busy())


class VideoJobTest(unittest.TestCase):
    def test_sentence_results_progress_and_history(self):
        pipe = _BlockingSentencePipe()
        store = _RecordingStore()
        base_ms = 1_700_000_000_000
        capture = _CaptureStub(frames=_frames(25), fps=10.0)
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="unused.mp4",
                mode="sentence",
                refine=True,
                api_key="sk-test",
                duration=2.5,
                frame_count=25,
                fps=10.0,
                pipeline_factory=lambda: pipe,
                store=store,
                start_wall_ms=base_ms,
            )
            self.assertTrue(pipe.started.wait(5))
            running = media.get_job(job_id, 7)
            self.assertEqual(running["status"], "running")
            self.assertEqual(running["results"], [])
            self.assertGreaterEqual(running["progress"], 0)
            self.assertLess(running["progress"], 100)
            self.assertTrue(running["message"])
            pipe.release.set()
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["progress"], 100)
        self.assertEqual(job["mode"], "sentence")
        self.assertEqual(job["duration"], 2.5)
        self.assertEqual(job["error"], "")
        self.assertTrue(job["saved"])
        self.assertEqual(
            job["results"],
            [
                {"kind": "sentence", "ts": 0, "words": ["你好"], "refined": "你好"},
                {"kind": "sentence", "ts": 1000, "words": ["谢谢"], "refined": ""},
                {"kind": "sentence", "ts": 2500, "words": ["再见"], "refined": ""},
            ],
        )
        self.assertEqual(pipe.warmups, 1)
        self.assertTrue(pipe.flushed)
        self.assertTrue(all(feed == (True, "sk-test") for feed in pipe.feeds))
        self.assertEqual(
            [(c["kind"], c["words"], c["refined"], c["conf"], c["ts"]) for c in store.calls],
            [
                ("sentence", ["你好"], "你好", None, base_ms),
                ("sentence", ["谢谢"], "", None, base_ms + 1000),
                ("sentence", ["再见"], "", None, base_ms + 2500),
            ],
        )
        self.assertEqual([c["user_id"] for c in store.calls], [7, 7, 7])
        self.assertIsNone(media.get_job(job_id, 8))

    def test_static_results_dedup_and_history(self):
        sequence = []
        for i in range(50):
            if i < 5:
                sequence.append(("谢谢", 0.9))
            elif i < 10:
                sequence.append((None, None))
            elif i < 15:
                sequence.append(("谢谢", 0.8))
            elif i < 20:
                sequence.append(("你好", 0.7))
            elif i < 25:
                sequence.append((None, None))
            else:
                sequence.append(("谢谢", 0.95))
        yolo = _SequenceYolo(sequence)
        store = _RecordingStore()
        base_ms = 1_700_000_000_000
        capture = _CaptureStub(frames=_frames(50), fps=10.0)
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="unused.mp4",
                mode="static",
                duration=5.0,
                frame_count=50,
                fps=10.0,
                yolo_factory=lambda: yolo,
                store=store,
                start_wall_ms=base_ms,
            )
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["mode"], "static")
        self.assertTrue(job["saved"])
        self.assertEqual(
            job["results"],
            [
                {"kind": "static", "ts": 0, "word": "谢谢", "conf": 0.9},
                {"kind": "static", "ts": 1000, "word": "谢谢", "conf": 0.8},
                {"kind": "static", "ts": 1500, "word": "你好", "conf": 0.7},
                {"kind": "static", "ts": 2500, "word": "谢谢", "conf": 0.95},
            ],
        )
        self.assertEqual([c["words"] for c in store.calls],
                         [["谢谢"], ["谢谢"], ["你好"], ["谢谢"]])
        self.assertEqual([c["conf"] for c in store.calls], [0.9, 0.8, 0.7, 0.95])
        self.assertEqual([c["ts"] for c in store.calls],
                         [base_ms, base_ms + 1000, base_ms + 1500, base_ms + 2500])
        self.assertEqual([c["kind"] for c in store.calls], ["static"] * 4)

    def test_failed_inference_sets_error_and_writes_nothing(self):
        pipe = _SentencePipe(fail=True)
        store = _RecordingStore()
        capture = _CaptureStub(frames=_frames(10), fps=10.0)
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="unused.mp4",
                mode="sentence",
                duration=1.0,
                frame_count=10,
                fps=10.0,
                pipeline_factory=lambda: pipe,
                store=store,
            )
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "error")
        self.assertTrue(job["error"])
        self.assertEqual(job["results"], [])
        self.assertFalse(job["saved"])
        self.assertEqual(store.calls, [])
        self.assertFalse(media.is_busy())

    def test_unreadable_capture_sets_error(self):
        store = _RecordingStore()
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(
            media.cv2, "VideoCapture", return_value=_CaptureStub(opened=False)
        ):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="unusable.mp4",
                mode="static",
                yolo_factory=lambda: _SequenceYolo([]),
                store=store,
            )
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "error")
        self.assertIn("无法打开视频", job["error"])
        self.assertFalse(media.is_busy())

    def test_missing_metadata_caps_sampled_frames(self):
        pipe = _SentencePipe(tail=None)
        store = _RecordingStore()
        capture = _CaptureStub(frames=_frames(media.MAX_SAMPLES + 50), fps=0.0, frame_count=0)
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="no-meta.mp4",
                mode="sentence",
                duration=0.0,
                frame_count=0,
                fps=0.0,
                pipeline_factory=lambda: pipe,
                store=store,
            )
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "done")
        self.assertEqual(pipe.calls, media.MAX_SAMPLES)
        self.assertEqual(job["results"], [])
        self.assertFalse(job["saved"])
        self.assertEqual(store.calls, [])

    def test_known_metadata_samples_full_video(self):
        pipe = _SentencePipe(tail=None)
        store = _RecordingStore()
        capture = _CaptureStub(frames=_frames(720), fps=24.0, frame_count=720)
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="24fps.mp4",
                mode="sentence",
                duration=30.0,
                frame_count=720,
                fps=24.0,
                pipeline_factory=lambda: pipe,
                store=store,
            )
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "done")
        self.assertEqual(pipe.calls, 360)
        self.assertFalse(job["saved"])

    def test_history_failure_marks_saved_false(self):
        pipe = _SentencePipe(by_call={0: {"words": ["你好"], "refined": ""}}, tail=None)
        store = _RecordingStore(fail=True)
        capture = _CaptureStub(frames=_frames(1), fps=10.0)
        self.assertTrue(media.try_acquire_slot())
        with mock.patch.object(media.cv2, "VideoCapture", return_value=capture):
            job_id = media.start_video_job(
                user_id=7,
                temp_path="unused.mp4",
                mode="sentence",
                duration=0.1,
                frame_count=1,
                fps=10.0,
                pipeline_factory=lambda: pipe,
                store=store,
            )
            job = _wait_job(job_id, 7)
        self.assertEqual(job["status"], "done")
        self.assertTrue(job["results"])
        self.assertFalse(job["saved"])


class _FakeUpload:
    def __init__(self, data: bytes = b"", filename: str = "a.png",
                 content_type: str = "image/png", size: int | None = None):
        self._data = data
        self.filename = filename
        self.content_type = content_type
        self.size = len(data) if size is None else size
        self._pos = 0

    async def read(self, n: int = -1):
        if self._pos >= len(self._data):
            return b""
        if n is None or n < 0:
            n = len(self._data) - self._pos
        chunk = self._data[self._pos:self._pos + n]
        self._pos += len(chunk)
        return chunk


class _FakeWebSocket:
    def __init__(self, cookies):
        self.cookies = cookies
        self.sent = []
        self.closed = None

    async def accept(self):
        pass

    async def send_json(self, msg):
        self.sent.append(msg)

    async def close(self, code=1000):
        self.closed = code


def _import_main_with_stubs():
    stubs = {}
    for name, attrs in {
        "inference.static_yolo": {"StaticYOLO": object},
        "inference.realtime_pipeline": {"RealtimePipeline": object},
    }.items():
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        stubs[name] = mod
    with mock.patch.dict(sys.modules, stubs):
        import backend.main as main_mod
    return main_mod


class MainBusyChecksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = _import_main_with_stubs()

    @classmethod
    def tearDownClass(cls):
        import backend

        if sys.modules.get("backend.main") is cls.main:
            sys.modules.pop("backend.main", None)
        if getattr(backend, "main", None) is cls.main:
            delattr(backend, "main")

    def test_image_rejected_when_camera_session_active(self):
        main = self.main
        with mock.patch.object(main, "_require_user", return_value={"id": 1}), \
                mock.patch.object(main, "_active_ws", object()):
            with self.assertRaises(main.HTTPException) as ctx:
                asyncio.run(main.api_media_image(object(), None))
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertIn("摄像头识别会话", ctx.exception.detail)

    def test_video_rejected_when_camera_session_active(self):
        main = self.main
        with mock.patch.object(main, "_require_user", return_value={"id": 1}), \
                mock.patch.object(main, "_active_ws", object()):
            with self.assertRaises(main.HTTPException) as ctx:
                asyncio.run(main.api_media_video(object(), None))
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertIn("摄像头识别会话", ctx.exception.detail)

    def test_image_rejected_when_media_busy(self):
        main = self.main
        self.assertTrue(media.try_acquire_slot())
        try:
            upload = _FakeUpload(_png_bytes())
            with mock.patch.object(main, "_require_user", return_value={"id": 1}), \
                    mock.patch.object(main, "_active_ws", None):
                with self.assertRaises(main.HTTPException) as ctx:
                    asyncio.run(main.api_media_image(object(), upload))
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertIn("媒体识别任务进行中", ctx.exception.detail)
        finally:
            media.release_slot()

    def test_video_rejected_when_media_busy(self):
        main = self.main
        self.assertTrue(media.try_acquire_slot())
        try:
            with mock.patch.object(main, "_require_user", return_value={"id": 1}), \
                    mock.patch.object(main, "_active_ws", None):
                with self.assertRaises(main.HTTPException) as ctx:
                    asyncio.run(main.api_media_video(object(), None))
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertIn("媒体识别任务进行中", ctx.exception.detail)
        finally:
            media.release_slot()

    def test_ws_rejected_with_4409_when_media_busy(self):
        main = self.main
        ws = _FakeWebSocket({main.SESSION_COOKIE: "tok"})
        self.assertTrue(media.try_acquire_slot())
        try:
            with mock.patch.object(main, "_active_ws", None), \
                    mock.patch.object(
                        main.storage,
                        "get_user_by_session",
                        return_value={"id": 1, "username": "u", "display_name": "u",
                                      "created_at": 0},
                    ):
                asyncio.run(main.ws_recog(ws))
            self.assertEqual(ws.closed, 4409)
            self.assertIsNone(main._active_ws)
            self.assertTrue(any(m.get("type") == "error" for m in ws.sent))
        finally:
            media.release_slot()

    def test_job_query_404_for_unknown_job(self):
        main = self.main
        with mock.patch.object(main, "_require_user", return_value={"id": 1}):
            with self.assertRaises(main.HTTPException) as ctx:
                asyncio.run(main.api_media_video_job("nope", object()))
        self.assertEqual(ctx.exception.status_code, 404)


class _Val:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Tensor:
    def __init__(self, values):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        return _Val(self.values[idx])

    def argmax(self):
        return _Val(max(range(len(self.values)), key=lambda i: self.values[i]))


class _Boxes:
    def __init__(self, confs, classes):
        self.conf = _Tensor(confs)
        self.cls = _Tensor(classes)

    def __len__(self):
        return len(self.conf)


class StaticYoloPredictOnceTest(unittest.TestCase):
    def _instance(self, confs, classes):
        from inference.static_yolo import StaticYOLO

        yolo = StaticYOLO.__new__(StaticYOLO)
        yolo.names = ["谢谢", "你好", "其他"]
        yolo.conf_threshold = 0.5
        boxes = _Boxes(confs, classes) if confs else None
        yolo.model = SimpleNamespace(
            predict=lambda frame, verbose=False: [SimpleNamespace(boxes=boxes)]
        )
        return yolo

    def test_returns_highest_confidence_box(self):
        yolo = self._instance([0.6, 0.9, 0.7], [2, 1, 0])
        self.assertEqual(yolo.predict_once(object()), ("你好", 0.9))

    def test_threshold_and_no_debounce(self):
        yolo = self._instance([0.4, 0.45], [0, 1])
        self.assertEqual(yolo.predict_once(object()), (None, None))
        yolo = self._instance([0.9], [0])
        self.assertEqual(yolo.predict_once(object()), ("谢谢", 0.9))
        self.assertEqual(yolo.predict_once(object()), ("谢谢", 0.9))

    def test_no_boxes_returns_none(self):
        yolo = self._instance([], [])
        self.assertEqual(yolo.predict_once(object()), (None, None))


if __name__ == "__main__":
    unittest.main()
