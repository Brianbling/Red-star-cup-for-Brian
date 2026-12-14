"""TFNet 连续手语识别封装（取巧实时化：段级识别，非逐帧流式）。

TFNet 是官方离线高精度模型（RGB 全帧 + 双向 BiLSTM + 频域分支，73.27M）。
本模块不改造其内部结构，只做包装：
    - 加载 checkpoint + 词表
    - 帧预处理（resize 256 → CenterCrop 224 → /127.5-1，与 TFNet 训练一致）
    - 复刻 collate_fn 的 left_pad=6 对齐 padding
    - 一次性前向整段 → CTC 贪心解码 → 词序列
得益于 RTX 5060 上前向只需 22-128ms（依窗口长度），"段级识别"能在实时体验下用。

外部依赖：torch / cv2 / numpy；TFNet-main 的 Net/DataProcessMoudle 模块。
"""

from __future__ import annotations

import csv
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import cv2

try:  # 包内导入（backend）；CLI 直跑时回落扁平导入
    from .runtime_config import path as _cfg_path, cfg as _cfg
except ImportError:  # pragma: no cover
    from runtime_config import path as _cfg_path, cfg as _cfg

TFNET_ROOT = Path(str(_cfg("paths.tfnet_root", "TFNet-main")))
if not TFNET_ROOT.is_absolute():
    TFNET_ROOT = Path(__file__).resolve().parent.parent / TFNET_ROOT
CE_CSL_ROOT = _cfg_path("paths.ce_csl_root", "E:/CE-CSL/CE-CSL")
DEFAULT_WEIGHTS = _cfg_path("paths.tfnet_weights", "TFNet-main/TFNet-CE-CSL-CSLDaily-32.46.pth")
VOCAB_SIZE = 3516  # TFNet 词表（3515 词 + PAD）
BLANK_ID = 0
PAD = "<PAD>"

_sys_path_set = False


def _ensure_sys_path() -> None:
    global _sys_path_set
    if not _sys_path_set:
        sys.path.insert(0, str(TFNET_ROOT))
        _sys_path_set = True


def _load_prewords() -> callable:
    """引入 TFNet 的 PreWords（去括号/去尾数字），与官方词表构建一致。"""
    _ensure_sys_path()
    from DataProcessMoudle import PreWords
    return PreWords


def build_idx2word(label_root: Path = CE_CSL_ROOT / "label") -> list[str]:
    """从 CE-CSL train/dev/test CSV 构建 TFNet 词表（与 checkpoint 对齐，3516）。"""
    label_root = Path(label_root)
    PreWords = _load_prewords()
    word_list: list[str] = []
    for split in ("train.csv", "dev.csv", "test.csv"):
        p = label_root / split
        with open(p, "r", encoding="utf-8") as f:
            for n, row in enumerate(csv.reader(f)):
                if n != 0:
                    word_list += PreWords(row[3].split("/"))  # Gloss 列 index 3
    idx2word = [PAD]
    idx2word.extend(sorted(set(word_list)))
    assert len(idx2word) == VOCAB_SIZE, f"词表 {len(idx2word)} != {VOCAB_SIZE}"
    return idx2word


def preprocess_frames(frames_rgb: np.ndarray) -> np.ndarray:
    """帧序列预处理：(T,H,W,3) RGB[0,255] → (T,3,224,224) float[-1,1]。

    与 TFNet 训练 __getitem__ 一致：resize 已由调用方做完(256)，此处 CenterCrop 224 + 归一化。
    """
    arr = np.array(frames_rgb)  # (T,256,256,3)
    T, H, W, C = arr.shape
    new_h = min(224, H)
    new_w = min(224, W)
    top = int(round((H - new_h) / 2.0))
    left = int(round((W - new_w) / 2.0))
    arr = arr[:, top:top + new_h, left:left + new_w, :]  # (T,224,224,3)
    arr = arr.transpose(0, 3, 1, 2)  # (T,3,224,224)
    arr = arr.astype(np.float32) / 127.5 - 1.0
    return arr


def pad_sample(frames: np.ndarray) -> tuple[np.ndarray, int]:
    """复刻 collate_fn（batch=1）：left_pad=6 + 右对齐到 total_stride 倍数。

    返回 (padded, videoLength)。
    """
    T = len(frames)
    total_stride = 4
    left_pad = 6
    right_pad = int(np.ceil(T / total_stride)) * total_stride - T + left_pad
    padded = np.concatenate([
        np.repeat(frames[0:1], left_pad, axis=0),
        frames,
        np.repeat(frames[-1:], right_pad, axis=0),
    ], axis=0)
    video_length = int(np.ceil(T / total_stride) * total_stride + 2 * left_pad)
    return padded, video_length


def greedy_decode(logprobs: torch.Tensor, lgt: torch.Tensor, blank_id: int = BLANK_ID) -> list[int]:
    """CTC 贪心解码：argmax 每帧 → unique_consecutive → 去 blank。

    logprobs: (T, 1, V) log 概率；lgt: (1,) 有效长度。
    """
    seq_len = int(lgt[0].item())
    pred = logprobs[:seq_len].argmax(dim=-1).squeeze(1)
    pred_ids: list[int] = []
    prev = -1
    for pid in pred.tolist():
        if pid != prev:
            pred_ids.append(pid)
            prev = pid
    pred_ids = [p for p in pred_ids if p != blank_id]
    return pred_ids


class TFNetRecognizer:
    """加载 TFNet 权重，提供段级识别（一段帧序列 → 词序列）。线程安全：被单推理线程独占。"""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        device: str = "cuda:0",
        label_root: Path = CE_CSL_ROOT / "label",
    ):
        _ensure_sys_path()
        self.device = torch.device(device)
        self.idx2word = build_idx2word(label_root)
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}

        import Net
        self.model = Net.moduleNet(
            hiddenSize=1024, wordSetNum=VOCAB_SIZE, moduleChoice="TFNet",
            device=self.device, dataSetName="CE-CSL"
        ).to(self.device)
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["moduleNet_state_dict"], strict=True)
        self.model.eval()
        self.logsoftmax = nn.LogSoftmax(dim=-1)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    @property
    def vocab(self) -> list[str]:
        return self.idx2word

    def recognize_frames(self, frames_rgb: np.ndarray) -> list[str]:
        """输入一段已 resize 到 256 的 RGB 帧序列 (T,256,256,3)，返回识别的词序列。

        供静默分段器调用：每段的手势帧传进来，整段过一次 TFNet。
        """
        if len(frames_rgb) < 8:
            return []
        arr = preprocess_frames(frames_rgb)
        padded, video_length = pad_sample(arr)
        seq = torch.from_numpy(padded).unsqueeze(0).to(self.device)  # (1,T,3,224,224)
        data_len = [torch.LongTensor([video_length])]  # CPU int64
        with torch.no_grad():
            out = self.model(seq, data_len, isTrain=False)
            logprobs5 = out[4]  # (T,1,V) 推理时 logProbs1==logProbs5
            lgt = out[5]
            lp = self.logsoftmax(logprobs5)
        pred_ids = greedy_decode(lp, lgt, BLANK_ID)
        return [self.idx2word[i] for i in pred_ids]


if __name__ == "__main__":
    # 冒烟自检：找第一个 dev 视频，读帧 → 识别
    import glob
    rec = TFNetRecognizer()
    print(f"model loaded, vocab={len(rec.vocab)}")
    vids = sorted(glob.glob(r"E:\CE-CSL\CE-CSL\video\dev\*\dev-00001.mp4"))
    if not vids:
        raise SystemExit("找不到测试视频")
    cap = cv2.VideoCapture(vids[0])
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        fr = cv2.resize(fr, (256, 256))
        frames.append(fr)
    cap.release()
    print("frames:", len(frames))
    words = rec.recognize_frames(np.array(frames))
    print("recognized:", " ".join(words))
