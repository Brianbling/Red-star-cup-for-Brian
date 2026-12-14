"""静默检测分段器：用相邻帧像素差把手势流切成"手势段"。

取巧实时化的核心——不依赖 MediaPipe 关键点，直接用 RGB 帧差做运动量检测。
手在动→帧差大(动态)；手静止→帧差小(静默)。静默持续够久→判定一段手势结束，
把这段时间的手势帧(动态段)返回给 TFNet 整段识别。

设计为流式：逐帧喂入 feed()，内部维护状态机，段结束返回该段帧序列。
"""

from __future__ import annotations

import numpy as np
import cv2


class SilenceSegmenter:
    """流式静默分段状态机。

    参数：
        motion_threshold: 相邻帧灰度均值差高于此阈值视为"手在动"（动态）。
                          帧已 resize 到固定尺寸且归一化到 [0,1] 或 [0,255]。
        silence_frames: 连续静止多少帧判定"一段结束"。
        min_segment_frames: 手势段最少帧数（太短的段忽略，避免误触）。
        max_segment_frames: 手势段最大帧数（超过则强制切段，防无限攒）。
    """

    def __init__(
        self,
        motion_threshold: float = 4.0,
        silence_frames: int = 8,
        min_segment_frames: int = 16,
        max_segment_frames: int = 120,
        frame_scale: float = 255.0,
    ):
        self.motion_threshold = motion_threshold
        self.silence_frames = silence_frames
        self.min_segment_frames = min_segment_frames
        self.max_segment_frames = max_segment_frames
        self.frame_scale = frame_scale

        self._prev_gray: np.ndarray | None = None
        self._frame_buffer: list[np.ndarray] = []   # 当前累计的动态段帧
        self._silence_count = 0
        self._in_segment = False

    def _diff(self, frame_bgr: np.ndarray) -> float:
        """当前帧 vs 前一帧的灰度均值绝对差。"""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._prev_gray is None:
            self._prev_gray = gray
            return 0.0
        diff = float(np.mean(np.abs(gray - self._prev_gray)))
        self._prev_gray = gray
        return diff

    def feed(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        """喂入一帧 BGR 图。若一段手势结束，返回该段的帧序列 (list[array],T,H,W)；
        否则返回 None。

        注意：这里返回的是已喂入的"动态帧"（含当前帧），供下游识别。
        """
        raw_diff = self._diff(frame_bgr)  # 原始灰度均值绝对差（0~255 量级）
        moving = raw_diff > self.motion_threshold
        self._frame_buffer.append(frame_bgr.copy())

        if moving:
            self._silence_count = 0
            self._in_segment = True
        else:
            self._silence_count += 1

        # 段长度超上限：强制切段
        if len(self._frame_buffer) >= self.max_segment_frames:
            return self._flush_segment(reset_prev=False)

        # 静默足够久且有过动态：切段
        if self._in_segment and self._silence_count >= self.silence_frames:
            return self._flush_segment()

        return None

    def _flush_segment(self, reset_prev: bool = True) -> np.ndarray | None:
        """把当前累计的帧作为一段返回，并清空状态。"""
        seg = self._frame_buffer
        self._frame_buffer = []
        self._silence_count = 0
        self._in_segment = False
        if reset_prev:
            self._prev_gray = None
        if len(seg) < self.min_segment_frames:
            return None
        return np.array(seg)

    def reset(self) -> None:
        self._prev_gray = None
        self._frame_buffer = []
        self._silence_count = 0
        self._in_segment = False


if __name__ == "__main__":
    # 冒烟自检：合成一段"静止→动→静止"序列，看能否切出段
    import numpy as np

    seg = SilenceSegmenter(motion_threshold=4.0, silence_frames=5, min_segment_frames=4)
    frames = []
    # 静止 20 帧
    for _ in range(20):
        frames.append((np.zeros((224, 224, 3), dtype=np.uint8)))
    # 动态 30 帧（逐渐移动的圆）
    for i in range(30):
        img = np.zeros((224, 224, 3), dtype=np.uint8)
        cv2.circle(img, (50 + i * 3, 112), 20, (255, 255, 255), -1)
        frames.append(img)
    # 静止 20 帧
    for _ in range(20):
        frames.append((np.zeros((224, 224, 3), dtype=np.uint8)))

    got = None
    for fr in frames:
        r = seg.feed(fr)
        if r is not None:
            got = r
    print("segment frames:", None if got is None else len(got))
