"""批量验证：VAD+TFNet 整句识别在 dev 视频上的近似 WER。

对多个 dev 视频：逐帧喂 SentenceRecognizer → 每个 VAD 触发的句子识别 → 拼接
与 dev.csv 真值(整句)做一个近似 WER + S/D/I 对比。
同时报告切句数分布（评估 VAD 切准程度）。

说明：这是"整段识别后拼接" vs "整句标签"的近似对比。VAD 可能把一句
切多/切少，导致词对不齐，所以 WER 是近似值，重点看"能否识别出核心词"。
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"D:\red star project\inference")
sys.path.insert(0, r"D:\red star project\TFNet-main")

import numpy as np
import cv2
import csv
import tqdm

from sentence_recognizer import SentenceRecognizer
from WER import WerList

LABEL_DIR = r"E:\CE-CSL\CE-CSL\label"
VIDEO_DIR = r"E:\CE-CSL\CE-CSL\video\dev"


def find_video(vid):
    for i in range(12):
        p = os.path.join(VIDEO_DIR, chr(65 + i), f"{vid}.mp4")
        if os.path.exists(p):
            return p
    return None


def main(limit=20):
    rec = SentenceRecognizer()
    print("SentenceRecognizer loaded")

    dev_labels = {}
    with open(os.path.join(LABEL_DIR, "dev.csv"), encoding="utf-8") as f:
        for n, row in enumerate(csv.reader(f)):
            if n == 0:
                continue
            dev_labels[row[0]] = row[3].replace("/", " ")

    vids = list(dev_labels.keys())[:limit]
    refs, hyps = [], []
    seg_counts = []
    results = []

    for vid in tqdm.tqdm(vids):
        mp4 = find_video(vid)
        if mp4 is None:
            continue
        rec.reset()
        cap = cv2.VideoCapture(mp4)
        sent_words = []
        n_seg = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            res = rec.feed(fr)
            if res is not None:
                sent_words.extend(res)
                n_seg += 1
        tail = rec.flush()
        if tail:
            sent_words.extend(tail)
            n_seg += 1
        cap.release()
        seg_counts.append(n_seg)
        ref = dev_labels[vid].strip()
        hyp = " ".join(sent_words)
        refs.append(ref)
        hyps.append(hyp)
        results.append((vid, ref, hyp, n_seg))

    if refs:
        w = WerList(references=refs, hypotheses=hyps)
        seg_counts = np.array(seg_counts)
        print("\n===== VAD+TFNet 整句识别 近似 WER =====")
        print(f"WER: {w['wer']:.2f}%  D:{w['del_rate']:.2f}%  I:{w['ins_rate']:.2f}%  S:{w['sub_rate']:.2f}%")
        print(f"n videos: {len(refs)}, 平均切句数: {seg_counts.mean():.1f} (min{seg_counts.min()}, max{seg_counts.max()})")
        # 存明细
        with open(r"D:\red star project\inference\_sentence_results.csv", "w", encoding="utf-8") as f:
            f.write("video,ref,hyp,seg\n")
            for vid, ref, hyp, seg in results:
                f.write(f"{vid},{ref},{hyp},{seg}\n")
        print("saved: _sentence_results.csv")
        # 打印前几个样本
        print("\n前5个样本:")
        for vid, ref, hyp, seg in results[:5]:
            print(f"  {vid}({seg}句) ref='{ref}' hyp='{hyp}'")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()
    main(args.limit)
