"""媒体文件识别（图片 / 视频）：上传校验、独立推理实例、并发互斥与异步任务。

摄像头 WS 与媒体识别不共享模型状态：图片是一次性 predict_once（无去抖），
使用调用方传入的静态 YOLO 实例；视频整句/静态模式各自创建独立实例，避免与摄像头
会话串状态。模块级 _slot 保证同一时刻只有一个媒体识别任务（图片或视频）在运行。
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
import uuid
from typing import Any, Callable

import cv2
import numpy as np

from backend import storage

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_VIDEO_SECONDS = 30.0
SAMPLE_FPS = 10
MAX_SAMPLES = int(MAX_VIDEO_SECONDS * SAMPLE_FPS) + 1
JOB_TTL_S = 3600
JOB_MAX_COUNT = 200
# 连续多少采样帧没有确认词后，同一词再次出现才视为一次新的手势
STATIC_ABSENT_RESET = 2

IMAGE_MIMES = frozenset({"image/jpeg", "image/png", "image/webp"})
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_EXTS = frozenset({".mp4", ".webm", ".mov", ".mkv", ".avi"})


class MediaError(Exception):
    """带 HTTP 状态码的媒体校验/处理错误，由 main 转成 HTTPException。"""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


# ---------------- 媒体推理槽位（图片推理与视频任务共享，同一时刻只允许一个） ----------------

_slot = threading.Lock()


def try_acquire_slot() -> bool:
    return _slot.acquire(blocking=False)


def release_slot() -> None:
    _slot.release()


def is_busy() -> bool:
    return _slot.locked()


# ---------------- 上传校验 ----------------


def _ext(filename: str | None) -> str:
    return os.path.splitext(filename or "")[1].lower()


def _mime(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


def validate_image_meta(
    filename: str | None, content_type: str | None, size: int | None = None
) -> None:
    if _mime(content_type) not in IMAGE_MIMES and _ext(filename) not in IMAGE_EXTS:
        raise MediaError(415, "仅支持 JPEG、PNG、WebP 格式的图片")
    if size is not None and size > MAX_IMAGE_BYTES:
        raise MediaError(413, "图片大小不能超过 10MB")


def validate_video_meta(
    filename: str | None, content_type: str | None, size: int | None = None
) -> None:
    if not _mime(content_type).startswith("video/") and _ext(filename) not in VIDEO_EXTS:
        raise MediaError(415, "仅支持 MP4、WebM、MOV、MKV、AVI 格式的视频")
    if size is not None and size > MAX_VIDEO_BYTES:
        raise MediaError(413, "视频大小不能超过 100MB")


def probe_video(path: str) -> dict:
    """用 cv2 元数据读时长；读不到 fps/帧数时返回 0，由处理阶段按采样帧数兜底限流。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise MediaError(400, "无法读取视频文件，请确认文件为有效的视频")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if not math.isfinite(fps) or fps <= 0:
        fps = 0.0
    if frame_count <= 0:
        frame_count = 0
    duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
    if duration > MAX_VIDEO_SECONDS + 0.1:
        raise MediaError(400, "视频时长超过 30 秒限制")
    return {"duration": duration, "frame_count": frame_count, "fps": fps}


def cleanup_temp(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


# ---------------- 图片识别 ----------------


def recognize_image(
    data: bytes, user_id: int, yolo: Any, store: Any = None
) -> dict:
    """调用方须先 try_acquire_slot()；解码、一次性检测并写历史。"""
    store = storage if store is None else store
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if frame is None:
        raise MediaError(400, "图片解码失败，请确认文件为有效的 JPEG/PNG/WebP 图片")
    word, conf = yolo.predict_once(frame)
    if word is None:
        return {
            "ok": True,
            "word": None,
            "conf": None,
            "message": "未识别到明确手势",
            "saved": False,
        }
    word = str(word)
    conf_val = float(conf) if conf is not None else None
    saved = False
    try:
        store.add_history(
            user_id, "static", [word], "", conf_val, int(time.time() * 1000)
        )
        saved = True
    except Exception as exc:
        print(f"[media] 图片识别历史写入失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return {
        "ok": True,
        "word": word,
        "conf": conf_val,
        "message": "",
        "saved": saved,
    }


# ---------------- 视频任务 ----------------

_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _prune_jobs(now: float | None = None) -> None:
    now = time.time() if now is None else now
    with _jobs_lock:
        for job_id in [
            jid
            for jid, rec in _jobs.items()
            if rec["finished_at"] is not None and now - rec["finished_at"] >= JOB_TTL_S
        ]:
            _jobs.pop(job_id, None)
        if len(_jobs) > JOB_MAX_COUNT:
            finished = sorted(
                (rec["finished_at"], jid)
                for jid, rec in _jobs.items()
                if rec["finished_at"] is not None
            )
            for _, jid in finished[: len(_jobs) - JOB_MAX_COUNT]:
                _jobs.pop(jid, None)


def _update_job(job_id: str, **fields: Any) -> None:
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is not None:
            rec["job"].update(fields)


def _finish_job(
    job_id: str,
    status: str,
    *,
    message: str,
    error: str = "",
    results: list | None = None,
    saved: bool | None = None,
) -> None:
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is None:
            return
        job = rec["job"]
        job.update(status=status, message=message, error=error)
        if status == "done":
            job["progress"] = 100
        if results is not None:
            job["results"] = results
        if saved is not None:
            job["saved"] = bool(saved)
        rec["finished_at"] = time.time()


def get_job(job_id: str, user_id: int) -> dict | None:
    _prune_jobs()
    with _jobs_lock:
        rec = _jobs.get(job_id)
        if rec is None or rec["user_id"] != user_id:
            return None
        job = rec["job"]
        results = []
        for item in job["results"]:
            if "words" in item:
                results.append({**item, "words": list(item["words"])})
            else:
                results.append(dict(item))
        return {
            "id": job["id"],
            "status": job["status"],
            "progress": job["progress"],
            "message": job["message"],
            "mode": job["mode"],
            "duration": job["duration"],
            "results": results,
            "error": job["error"],
            "saved": job["saved"],
        }


def start_video_job(
    *,
    user_id: int,
    temp_path: str,
    mode: str,
    refine: bool = False,
    api_key: str = "",
    duration: float = 0.0,
    frame_count: int = 0,
    fps: float = 0.0,
    pipeline_factory: Callable[[], Any] | None = None,
    yolo_factory: Callable[[], Any] | None = None,
    store: Any = None,
    start_wall_ms: int | None = None,
) -> str:
    """启动后台任务；调用方须已持有 _slot，任务线程结束时会释放它。"""
    if mode not in ("sentence", "static"):
        raise MediaError(400, "mode 必须为 sentence 或 static")
    _prune_jobs()
    job_id = uuid.uuid4().hex
    wall_ms = int(time.time() * 1000) if start_wall_ms is None else int(start_wall_ms)
    with _jobs_lock:
        _jobs[job_id] = {
            "user_id": user_id,
            "job": {
                "id": job_id,
                "status": "queued",
                "progress": 0,
                "message": "排队中…",
                "mode": mode,
                "duration": round(float(duration or 0.0), 2),
                "results": [],
                "error": "",
                "saved": False,
            },
            "created_at": time.time(),
            "finished_at": None,
        }
    try:
        thread = threading.Thread(
            target=_video_worker,
            kwargs=dict(
                job_id=job_id,
                user_id=user_id,
                temp_path=str(temp_path),
                mode=mode,
                refine=bool(refine),
                api_key=str(api_key or ""),
                duration=float(duration or 0.0),
                frame_count=int(frame_count or 0),
                fps=float(fps or 0.0),
                pipeline_factory=pipeline_factory,
                yolo_factory=yolo_factory,
                store=storage if store is None else store,
                start_wall_ms=wall_ms,
            ),
            name=f"media-video-{job_id[:8]}",
            daemon=True,
        )
        thread.start()
    except Exception:
        with _jobs_lock:
            _jobs.pop(job_id, None)
        raise
    return job_id


def _default_pipeline() -> Any:
    from inference.realtime_pipeline import RealtimePipeline

    return RealtimePipeline(device="cuda:0", use_refine=False)


def _default_yolo() -> Any:
    from inference.static_yolo import StaticYOLO

    return StaticYOLO()


def _ts_ms(frame_idx: int, fps: float, sample_idx: int) -> int:
    if fps > 0:
        return int(round(frame_idx / fps * 1000))
    return int(round(sample_idx / SAMPLE_FPS * 1000))


def _report_progress(
    job_id: str,
    sample_idx: int,
    expected: int | None,
    ts: int,
    duration: float,
    sample_cap: int,
) -> None:
    total = expected if expected else sample_cap
    pct = 5 + int(85 * min(1.0, sample_idx / max(1, total)))
    pct = max(5, min(95, pct))
    if duration > 0:
        sec = min(ts / 1000.0, duration)
        message = f"正在识别 {sec:.1f}/{duration:.1f} 秒…"
    else:
        message = f"正在识别第 {sample_idx} 帧…"
    _update_job(job_id, progress=pct, message=message)


def _run_sentence(
    cap: Any,
    pipe: Any,
    refine: bool,
    api_key: str,
    step: int,
    expected: int | None,
    duration: float,
    fps: float,
    job_id: str,
    sample_cap: int,
) -> list[dict]:
    results: list[dict] = []
    frame_idx = 0
    sample_idx = 0
    last_ts = 0
    while sample_idx < sample_cap:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        ts = _ts_ms(frame_idx, fps, sample_idx)
        sample_idx += 1
        res = pipe.feed(frame, refine=refine, api_key=api_key)
        if res is not None:
            words = [str(w) for w in res.get("words", []) or []]
            if words:
                results.append(
                    {
                        "kind": "sentence",
                        "ts": ts,
                        "words": words,
                        "refined": str(res.get("refined", "") or ""),
                    }
                )
        last_ts = ts
        _report_progress(job_id, sample_idx, expected, ts, duration, sample_cap)
        frame_idx += 1
    tail = pipe.flush(refine=refine, api_key=api_key)
    if tail is not None:
        words = [str(w) for w in tail.get("words", []) or []]
        if words:
            ts = max(last_ts, int(round(duration * 1000))) if duration > 0 else last_ts
            results.append(
                {
                    "kind": "sentence",
                    "ts": ts,
                    "words": words,
                    "refined": str(tail.get("refined", "") or ""),
                }
            )
    return results


def _run_static(
    cap: Any,
    yolo: Any,
    step: int,
    expected: int | None,
    duration: float,
    fps: float,
    job_id: str,
    sample_cap: int,
) -> list[dict]:
    results: list[dict] = []
    frame_idx = 0
    sample_idx = 0
    last_word: str | None = None
    absent = 0
    while sample_idx < sample_cap:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step != 0:
            frame_idx += 1
            continue
        ts = _ts_ms(frame_idx, fps, sample_idx)
        sample_idx += 1
        word, conf = yolo.infer(frame)
        if word is None:
            absent += 1
            if absent >= STATIC_ABSENT_RESET:
                last_word = None
        else:
            absent = 0
            word = str(word)
            if word != last_word:
                results.append(
                    {
                        "kind": "static",
                        "ts": ts,
                        "word": word,
                        "conf": float(conf) if conf is not None else None,
                    }
                )
                last_word = word
        _report_progress(job_id, sample_idx, expected, ts, duration, sample_cap)
        frame_idx += 1
    return results


def _write_history(
    store: Any, user_id: int, results: list[dict], start_wall_ms: int
) -> bool:
    ok = True
    for item in results:
        try:
            ts = int(start_wall_ms) + int(item.get("ts") or 0)
            if item["kind"] == "sentence":
                store.add_history(
                    user_id,
                    "sentence",
                    list(item["words"]),
                    str(item.get("refined", "")),
                    None,
                    ts,
                )
            else:
                store.add_history(
                    user_id, "static", [item["word"]], "", item.get("conf"), ts
                )
        except Exception as exc:
            ok = False
            print(f"[media] 视频识别历史写入失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return ok


def _video_worker(
    *,
    job_id: str,
    user_id: int,
    temp_path: str,
    mode: str,
    refine: bool,
    api_key: str,
    duration: float,
    frame_count: int,
    fps: float,
    pipeline_factory: Callable[[], Any] | None,
    yolo_factory: Callable[[], Any] | None,
    store: Any,
    start_wall_ms: int,
) -> None:
    cap = None
    try:
        _update_job(job_id, status="running", progress=1, message="正在加载模型…")
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise MediaError(400, "无法打开视频文件，请确认文件为有效的视频")
        step = max(1, int(round(fps / SAMPLE_FPS))) if fps > 0 else 1
        expected = None
        if frame_count > 0 and fps > 0:
            expected = max(1, (frame_count + step - 1) // step)
        sample_cap = max(MAX_SAMPLES, expected + 1) if expected else MAX_SAMPLES
        if mode == "sentence":
            pipe = (pipeline_factory or _default_pipeline)()
            pipe.warmup()
            _update_job(job_id, progress=5, message="正在识别…")
            results = _run_sentence(
                cap, pipe, refine, api_key, step, expected, duration, fps, job_id,
                sample_cap,
            )
        else:
            yolo = (yolo_factory or _default_yolo)()
            _update_job(job_id, progress=5, message="正在识别…")
            results = _run_static(
                cap, yolo, step, expected, duration, fps, job_id, sample_cap
            )
        saved = False
        if results:
            _update_job(job_id, progress=98, message="正在保存历史…")
            saved = _write_history(store, user_id, results, start_wall_ms)
        _finish_job(
            job_id, "done", message="识别完成", results=results, saved=saved
        )
    except MediaError as exc:
        _finish_job(job_id, "error", message="处理失败", error=exc.detail)
    except Exception as exc:
        print(f"[media] 视频任务失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        _finish_job(
            job_id,
            "error",
            message="处理失败",
            error=f"识别失败: {type(exc).__name__}: {exc}",
        )
    finally:
        if cap is not None:
            cap.release()
        cleanup_temp(temp_path)
        release_slot()
