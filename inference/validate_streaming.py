"""取巧实时化验证：静默分段 + 段级 TFNet 识别。

对 CE-CSL dev 视频逐帧仿真"实时流"：
    逐帧读入 → SilenceSegmenter 静默切段 → 每段过 TFNetRecognizer 识别 → 段词序列
最终把所有段的词拼接，与 dev.csv 原始标签做近似对比，并用 WerList 报一个近似 WER。

这只是"取巧实时化"管道的可行性验证（分段能否match、能否识别出段内词），
不是 TFNet 原生整句 34% 的复现（那是整句一次过，无分段损失）。
"""

from __future__ import annotations

import csv
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import cv2
import tqdm

sys.path.insert(0, str(Path(r"D:\red star project\inference")))
sys.path.insert(0, r"D:\red star project\TFNet-main")
from tfnet_recognizer import TFNetRecognizer, build_idx2word, CE_CSL_ROOT
from segmenter import SilenceSegmenter
from WER import WerList

LABEL_DIR = CE_CSL_ROOT / "label"
VIDEO_DIR = CE_CSL_ROOT / "video" / "dev"


def load_dev_labels(label_dir: Path) -> dict[str, list[str]]:
    idx2word = build_idx2word(label_dir)
    word2idx = {w: i for i, w in enumerate(idx2word)}
    labels: dict[str, list[str]] = {}
    with open(label_dir / "dev.csv", "r", encoding="utf-8") as f:
        for n, row in enumerate(csv.reader(f)):
            if n == 0:
                continue
            vid = row[0]
            gloss = row[3]
            # 用和 TFNet 词表一致的 PreWords 清洗（从 DataProcessMoudle 引入）
            from DataProcessMoudle import PreWords
            words = PreWords(gloss.split("/"))
            labels[vid] = [w for w in words if w in word2idx]
    return labels


def find_video(vid: str) -> str | None:
    for i in range(12):
        sub = chr(ord("A") + i)
        p = VIDEO_DIR / sub / f"{vid}.mp4"
        if p.exists():
            return str(p)
    return None


def main(limit: int = 0):
    rec = TFNetRecognizer()
    print(f"TFNet loaded, vocab={len(rec.vocab)}")

    dev_labels = load_dev_labels(LABEL_DIR)
    print(f"dev labels: {len(dev_labels)}")

    # 分段识别 + 汇总对比
    total_ref: list[str] = []
    total_hyp: list[str] = []
    n_segments = 0
    results = []

    items = list(dev_labels.items())
    if limit > 0:
        items = items[:limit]

    for vid, ref_words in tqdm.tqdm(items):
        mp4 = find_video(vid)
        if mp4 is None:
            continue
        cap = cv2.VideoCapture(mp4)
        seg = SilenceSegmenter(
            motion_threshold=4.0, silence_frames=8, min_segment_frames=16, max_segment_frames=120
        )
        hyp_words: list[str] = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fr = cv2.resize(fr, (256, 256))
            seg_frames = seg.feed(fr)
            if seg_frames is not None:
                # seg_frames 是 (T,256,256,3) BGR，转 RGB
                rgb = np.array(seg_frames)[:, :, :, ::-1]
                words = rec.recognize_frames(rgb)
                hyp_words.extend(words)
                n_segments += 1
        # 视频末尾残留段
        tail = seg.feed(np.zeros((256, 256, 3), dtype=np.uint8))
        if tail is not None:
            rgb = np.array(tail)[:, :, :, ::-1]
            hyp_words.extend(rec.recognize_frames(rgb))

        total_ref.append(" ".join(ref_words))
        total_hyp.append(" ".join(hyp_words))
        results.append((vid, " ".join(ref_words), " ".join(hyp_words)))

    if total_ref:
        w = WerList(references=total_ref, hypotheses=total_hyp)
        print("\n===== 取巧实时化（分段+TFNet）近似 WER =====")
        print(f"WER: {w['wer']:.2f}%  D:{w['del_rate']:.2f}%  I:{w['ins_rate']:.2f}%  S:{w['sub_rate']:.2f}%")
        print(f"n videos: {len(total_ref)}, n segments: {n_segments}")
        # 存明细
        with open(r"D:\red star project\inference\_streaming_results.csv", "w", encoding="utf-8") as f:
            f.write("video,ref,hyp\n")
            for vid, ref, hyp in results:
                f.write(f"{vid},{ref},{hyp}\n")
        print("saved: D:/red star project/inference/_streaming_results.csv")


if __name__ == "__main__":
    limit = int(os.environ.get("DSH_LIMIT", "0"))
    main(limit)
