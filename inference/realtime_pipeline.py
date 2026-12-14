"""实时整句识别管道（取巧实时化）：SentenceRecognizer + DeepSeek 修正。

对摄像头/视频逐帧：VAD 切句 → TFNet 整句识别词 → (可选) DeepSeek 改写成通顺中文。
`feed(frame)` 在一句说完时返回 {"words": [...], "refined": "..."}，否则 None。
refined 依赖 DeepSeek API；未开启/未配置 key/单词句时 refined 为空串。
网络失败由 refine_text 降级返回原词序列。

用法：
    pipe = RealtimePipeline(api_key="sk-...")   # 或 DSH_DS_KEY 环境变量
    res = pipe.feed(frame_bgr)
    if res: print(res["refined"] or " ".join(res["words"]))
"""

from __future__ import annotations

import os
import warnings

warnings.filterwarnings("ignore")

try:  # 包内导入（backend）；CLI 直跑时回落扁平导入
    from .sentence_recognizer import SentenceRecognizer
    from .text_refine import refine_text
except ImportError:  # pragma: no cover
    from sentence_recognizer import SentenceRecognizer
    from text_refine import refine_text


class RealtimePipeline:
    """整句管道。识别器惰性构建（TFNet 838MB + MediaPipe），避免服务启动就卡十秒。"""

    def __init__(self, api_key: str | None = None, device="cuda:0", use_refine: bool = True):
        self._device = device
        self._rec: SentenceRecognizer | None = None
        self._api_key = api_key if api_key is not None else os.environ.get("DSH_DS_KEY", "")
        self._use_refine = use_refine and bool(self._api_key)

    @property
    def _recognizer(self) -> SentenceRecognizer:
        if self._rec is None:
            self._rec = SentenceRecognizer(device=self._device)
        return self._rec

    @property
    def loaded(self) -> bool:
        """识别器是否已真正构建（区别于"对象存在"）。"""
        return self._rec is not None

    @property
    def is_loaded(self) -> bool:
        return self.loaded

    def warmup(self) -> None:
        """显式触发模型加载，便于启动期预热或健康检查真实反映状态。"""
        _ = self._recognizer

    def reset(self):
        if self._rec is not None:
            self._rec.reset()

    def feed(
        self,
        frame_bgr,
        refine: bool | None = None,
        api_key: str | None = None,
    ) -> dict | None:
        """喂入一帧。一句话说完返回 {words, refined}；否则 None。

        refine 显式给定时按它决定是否调 LLM（Web 层由前端开关控制）；
        不给则用构造时的 use_refine（CLI 直跑行为不变）。
        api_key 显式给定时覆盖构造时/环境变量的 key（Web 层 key 按会话下发）。
        """
        words = self._recognizer.feed(frame_bgr)
        if words is None:
            return None
        return {"words": words, "refined": self._maybe_refine(words, refine, api_key)}

    def flush(self, refine: bool | None = None, api_key: str | None = None) -> dict | None:
        words = self._recognizer.flush()
        if words is None:
            return None
        return {"words": words, "refined": self._maybe_refine(words, refine, api_key)}

    def _maybe_refine(
        self,
        words: list[str],
        refine: bool | None,
        api_key: str | None = None,
    ) -> str:
        if refine is None:
            refine = self._use_refine
        key = self._api_key if api_key is None else api_key
        # 单词句改写没有意义（LLM 容易凭空补内容），保持原样
        if not refine or not key or len(words) < 2:
            return ""
        return refine_text(" ".join(words), api_key=key)


if __name__ == "__main__":
    import sys
    import cv2

    sys.path.insert(0, r"D:\red star project\inference")
    rec = RealtimePipeline()
    print("loaded, use_refine:", rec._use_refine)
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
            print("词:", " ".join(res["words"]), "| 修正:", res["refined"] or "(无)")
    tail = rec.flush()
    if tail:
        print("尾词:", " ".join(tail["words"]), "| 修正:", tail["refined"] or "(无)")
    cap.release()
