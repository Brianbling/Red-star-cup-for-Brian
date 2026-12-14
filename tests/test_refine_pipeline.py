"""回归测试：LLM 文本修正的 API Key 传递与降级行为。

本机最小验证环境可能只有标准库 + pyyaml，因此这里 stub 掉带
numpy/cv2/mediapipe 依赖的 sentence_recognizer，只测 RealtimePipeline
的 key 传递逻辑与 text_refine 的请求构造。不发起任何网络请求。
"""

from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _StubRecognizer:
    words = ["上班", "时间"]

    def __init__(self, device="cuda:0"):
        self.device = device

    def feed(self, frame_bgr):
        return list(self.words)

    def flush(self):
        return list(self.words)

    def reset(self):
        pass


if "inference.sentence_recognizer" not in sys.modules:
    _stub = types.ModuleType("inference.sentence_recognizer")
    _stub.SentenceRecognizer = _StubRecognizer
    sys.modules["inference.sentence_recognizer"] = _stub

from inference import realtime_pipeline as rp  # noqa: E402
from inference import text_refine as tr  # noqa: E402


class _FakeRecognizer:
    def __init__(self, words=None):
        self.words = ["上班", "时间"] if words is None else words

    def feed(self, frame_bgr):
        return list(self.words)

    def flush(self):
        return list(self.words)


class RealtimePipelineRefineTest(unittest.TestCase):
    def _pipe(self, **kwargs):
        pipe = rp.RealtimePipeline(api_key="", use_refine=False, **kwargs)
        pipe._rec = _FakeRecognizer()
        return pipe

    def test_feed_forwards_frontend_api_key(self):
        pipe = self._pipe()
        with mock.patch.object(rp, "refine_text", return_value="自然句子") as refine:
            res = pipe.feed(object(), refine=True, api_key="sk-frontend")
        self.assertEqual(res, {"words": ["上班", "时间"], "refined": "自然句子"})
        refine.assert_called_once_with("上班 时间", api_key="sk-frontend")

    def test_flush_forwards_frontend_api_key(self):
        pipe = self._pipe()
        with mock.patch.object(rp, "refine_text", return_value="自然句子") as refine:
            res = pipe.flush(refine=True, api_key="sk-frontend")
        self.assertEqual(res, {"words": ["上班", "时间"], "refined": "自然句子"})
        refine.assert_called_once_with("上班 时间", api_key="sk-frontend")

    def test_missing_key_returns_empty_refined_without_network(self):
        pipe = self._pipe()
        with mock.patch.object(rp, "refine_text") as refine:
            for res in (pipe.feed(object(), refine=True, api_key=""), pipe.flush(refine=True, api_key="")):
                self.assertEqual(res["refined"], "")
        refine.assert_not_called()

    def test_refine_off_returns_empty_refined(self):
        pipe = self._pipe()
        with mock.patch.object(rp, "refine_text") as refine:
            res = pipe.feed(object(), refine=False, api_key="sk-frontend")
        self.assertEqual(res["refined"], "")
        refine.assert_not_called()

    def test_constructor_key_used_when_api_key_omitted(self):
        pipe = rp.RealtimePipeline(api_key="sk-constructor", use_refine=True)
        pipe._rec = _FakeRecognizer()
        with mock.patch.object(rp, "refine_text", return_value="自然句子") as refine:
            res = pipe.feed(object())
        self.assertEqual(res["refined"], "自然句子")
        refine.assert_called_once_with("上班 时间", api_key="sk-constructor")

    def test_single_word_not_refined(self):
        pipe = self._pipe()
        pipe._rec = _FakeRecognizer(["好"])
        with mock.patch.object(rp, "refine_text") as refine:
            res = pipe.feed(object(), refine=True, api_key="sk-frontend")
        self.assertEqual(res["refined"], "")
        refine.assert_not_called()


class _FakeResponse:
    def __init__(self, payload: dict):
        self._data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self):
        return self._data


class RefineTextTest(unittest.TestCase):
    def test_uses_passed_api_key_in_authorization_header(self):
        payload = {"choices": [{"message": {"content": "上班时间固定。"}}]}
        with mock.patch.object(tr.urllib.request, "urlopen", return_value=_FakeResponse(payload)) as urlopen:
            out = tr.refine_text("上班 时间", api_key="sk-test")
        self.assertEqual(out, "上班时间固定。")
        req = urlopen.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer sk-test")
        body = json.loads(req.data.decode("utf-8"))
        self.assertIn("上班 时间", body["messages"][1]["content"])

    def test_empty_key_returns_original_without_network(self):
        with mock.patch.object(tr.urllib.request, "urlopen") as urlopen:
            out = tr.refine_text("上班 时间", api_key="")
        self.assertEqual(out, "上班 时间")
        urlopen.assert_not_called()

    def test_network_failure_degrades_to_original_words(self):
        with mock.patch.object(tr.urllib.request, "urlopen", side_effect=URLError("offline")):
            out = tr.refine_text("上班 时间", api_key="sk-test")
        self.assertEqual(out, "上班 时间")


if __name__ == "__main__":
    unittest.main()
