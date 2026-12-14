"""整句实时识别器：手部运动停顿(VAD)切句 + TFNet 整句识别。

针对"一句一句来"场景：检测手部运动的"动→停→动"节奏，
一句话说完(手静止持续够久) → 触发 TFNet 整句识别(吃完整句，接近 34%)。

设计为流式，`feed(frame_bgr)` 逐帧喂入，一句话说完时返回识别的整句词。
可同时接摄像头(backend)和离线条仿真(视频逐帧)。

依赖：tfnet_recognizer.TFNetRecognizer + mediapipe HandLandmarker。
"""

from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import cv2

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

try:  # 包内导入（backend）；CLI 直跑时回落扁平导入
    from .tfnet_recognizer import TFNetRecognizer
    from .runtime_config import path as _cfg_path, cfg as _cfg
except ImportError:  # pragma: no cover
    from tfnet_recognizer import TFNetRecognizer
    from runtime_config import path as _cfg_path, cfg as _cfg

LANDMARKER_MODEL = str(_cfg_path("paths.mediapipe_landmarker", "models/hand_landmarker.task"))


def _create_landmarker() -> HandLandmarker:
    opts = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARKER_MODEL),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    return HandLandmarker.create_from_options(opts)


def _hand_motion_and_frame(landmarker, frame_bgr, size: int = 256):
    """一次 MediaPipe 检测同时产出：手部运动信号 + 已缩放并转 RGB 的帧。

    运动信号 = 第一只手的(腕+中指根)四点坐标；无手时 None。
    返回 (motion, rgb_frame)。每帧只跑一次检测是刻意的——MediaPipe IMAGE 模式
    实测 ~60ms/帧，跑两遍会让整句模式跟不上前端 10fps。
    """
    res = landmarker.detect(Image(image_format=ImageFormat.SRGB,
                                  data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
    motion = None
    if res.hand_landmarks:
        lm0 = res.hand_landmarks[0]
        motion = np.array([lm0[0].x, lm0[0].y, lm0[9].x, lm0[9].y], dtype=np.float32)
    rgb = cv2.resize(frame_bgr, (size, size))[:, :, ::-1]  # BGR→RGB
    return motion, rgb


class SentenceVAD:
    """手部运动停顿检测：一句说完边界。

    自适应阈值(位移中位数 × motion_mult)判定"动/静"。
    静默持续 silence_frames 帧 → 一句话说完，返回该句帧范围。
    """

    def __init__(self, motion_mult=None, silence_frames=None, min_sentence_frames=None,
                 max_sentence_frames=None, tail_grace=None):
        # 默认值来自 config.yaml 的 sentence.vad 段（缺配置时用同名硬编码兜底）
        self.motion_mult = float(_cfg("sentence.vad.motion_mult", 2.5) if motion_mult is None else motion_mult)
        self.silence_frames = int(_cfg("sentence.vad.silence_frames", 20) if silence_frames is None else silence_frames)
        self.min_sentence_frames = int(
            _cfg("sentence.vad.min_sentence_frames", 20) if min_sentence_frames is None else min_sentence_frames)
        self.max_sentence_frames = int(
            _cfg("sentence.vad.max_sentence_frames", 520) if max_sentence_frames is None else max_sentence_frames)
        self.tail_grace = int(_cfg("sentence.vad.tail_grace", 6) if tail_grace is None else tail_grace)
        self._prev_kp = None
        self._motions = []
        self._frame_idx = 0
        self._active_start = None
        self._last_active_frame = None
        self._silence_count = 0
        self._was_active = False

    def reset(self):
        self._prev_kp = None
        self._motions = []
        self._frame_idx = 0
        self._active_start = None
        self._last_active_frame = None
        self._silence_count = 0
        self._was_active = False

    def feed(self, motion) -> dict | None:
        frame_idx = self._frame_idx
        self._frame_idx += 1
        if motion is None:
            m = 0.0
        else:
            if self._prev_kp is not None:
                m = float(np.mean(np.linalg.norm(
                    motion.reshape(2, 2) - self._prev_kp.reshape(2, 2), axis=1)))
            else:
                m = 0.0
            self._prev_kp = motion
        self._motions.append(m)
        med = float(np.median(self._motions)) if self._motions else 0.0
        thr = max(med * self.motion_mult, 0.002)
        moving = m > thr

        if moving:
            self._silence_count = 0
            if self._active_start is None:
                self._active_start = frame_idx
            self._last_active_frame = frame_idx
            self._was_active = True
        else:
            self._silence_count += 1

        if (self._active_start is not None and
                (frame_idx - self._active_start) >= self.max_sentence_frames):
            return self._trigger(frame_idx)
        if self._was_active and self._silence_count >= self.silence_frames:
            end = self._last_active_frame + self.tail_grace
            return self._trigger(end)
        return None

    def _trigger(self, end_frame):
        start = self._active_start
        self._active_start = None
        self._last_active_frame = None
        self._silence_count = 0
        self._was_active = False
        if start is None or (end_frame - start) < self.min_sentence_frames:
            return None
        return {"start_frame": start, "end_frame": min(end_frame, max(0, self._frame_idx - 1))}


class SentenceRecognizer:
    """整合 VAD + TFNet：逐帧喂入，一句说完返回整句识别词。

    线程安全：应被单个推理线程独占（同 backend 的 yolo-infer）。
    """

    def __init__(self, device="cuda:0"):
        self._tfnet = TFNetRecognizer(device=device)
        self._lm = _create_landmarker()
        self._vad = SentenceVAD()
        self._min_segment_frames = int(_cfg("sentence.min_segment_frames", 8))
        self._frame_buffer = []   # 当前句的 RGB 帧（256×256，已由 _hand_motion_and_frame 转换）

    @property
    def is_loaded(self) -> bool:
        return self._tfnet.is_loaded

    def reset(self):
        self._vad.reset()
        self._frame_buffer = []

    def feed(self, frame_bgr) -> list[str] | None:
        """喂入一帧 BGR 图。一句话说完则返回该句的整句识别词；否则 None。

        关键点每帧只算一次：手部运动信号（VAD 用）与送模型的 RGB 帧来自同一次
        MediaPipe 结果，避免每帧跑两遍检测。
        """
        motion, rgb = _hand_motion_and_frame(self._lm, frame_bgr)
        vy = self._vad.feed(motion)
        self._frame_buffer.append(rgb)
        if vy is None:
            return None
        start, end = vy["start_frame"], vy["end_frame"]
        seg_rgb = np.array(self._frame_buffer[start:end + 1])
        # 清空已消费的帧缓存（保留触发点之后可能的新句首）
        if end + 1 < len(self._frame_buffer):
            self._frame_buffer = self._frame_buffer[end + 1:]
        else:
            self._frame_buffer = []
        if len(seg_rgb) < self._min_segment_frames:
            return None
        return self._tfnet.recognize_frames(seg_rgb)

    def flush(self) -> list[str] | None:
        """视频/流结束时强制识别残余句。"""
        if self._frame_buffer and len(self._frame_buffer) >= self._min_segment_frames:
            seg_rgb = np.array(self._frame_buffer)
            self._frame_buffer = []
            return self._tfnet.recognize_frames(seg_rgb)
        return None


if __name__ == "__main__":
    # 冒烟自检：单视频逐帧仿真
    import sys
    sys.path.insert(0, r"D:\red star project\inference")
    rec = SentenceRecognizer()
    print("loaded")
    vid = sys.argv[1] if len(sys.argv) > 1 else "dev-00004"
    for i in range(12):
        p = rf"E:\CE-CSL\CE-CSL\video\dev\{chr(65+i)}\{vid}.mp4"
        if os.path.exists(p):
            vp = p
            break
    cap = cv2.VideoCapture(vp)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        res = rec.feed(fr)
        if res is not None:
            print("句:", " ".join(res))
    tail = rec.flush()
    if tail:
        print("尾句:", " ".join(tail))
    cap.release()
