"""无声之眼 CSL 后端：FastAPI + WebSocket 手语识别。

两种识别模式（前端按会话切换）：
- sentence（默认，主路）：MediaPipe 手部运动 VAD 切句 → TFNet 整句识别 → 可选 LLM 通顺化
- static（旁路）：YOLO 静态手势 35 类 + 同类别连续帧防抖

上行 {type:"frame", data:"data:image/jpeg;base64,...", ts}
     {type:"mode", mode:"sentence"|"static"}
     {type:"config", refine:bool, api_key:str}
下行 {type:"words"|"sentence"|"static_word"|"error", ...}

推理跑在独立后台线程（queue.Queue 通道），WS 事件循环不阻塞。
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import cv2
import numpy as np

from backend import media, storage
from inference.runtime_config import cfg, path as cfg_path
from inference.static_yolo import StaticYOLO
from inference.realtime_pipeline import RealtimePipeline

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
INDEX_HTML = FRONTEND_DIR / "index.html"
CERT_DIR = ROOT / "certs"

# 平板经局域网访问需 secure context 才能用摄像头（getUserMedia），
# 唯一可用路径是 HTTPS。证书就绪即走 TLS；本机调试可设 NO_HTTPS=1 或 --no-https。
DEFAULT_HOST = str(cfg("server.host", "0.0.0.0"))
DEFAULT_PORT = int(cfg("server.port", 8000))
# 整句模式空闲兜底：超过该时长无新帧就把已攒的手势帧送去识别
IDLE_FLUSH_S = float(cfg("sentence.idle_flush_s", 1.5))
# 整句模式抽帧步长：MediaPipe 单帧 ~60-90ms 比前端 10fps 慢，逐帧喂会让队列无界增长
FEED_STRIDE = max(1, int(cfg("sentence.feed_stride", 2)))
PERF_LOG_EVERY = max(0, int(cfg("sentence.perf_log_every", 100)))

app = FastAPI(title="无声之眼 CSL 实时手语识别")

# 后台推理线程持有（单线程独占访问，勿在其他线程调用）
_models: dict = {"yolo": None, "pipeline": None}
_mode = "sentence"          # 当前会话识别模式
_refine = {"on": bool(cfg("refine.enabled", False)), "key": os.environ.get("DSH_DS_KEY", "")}
_active_ws: Optional[WebSocket] = None   # 当前占用推理线程的 WS（进程级单识别会话）

# 后台推理线程与 WS 事件循环之间的通道
_in_q: queue.Queue = queue.Queue(maxsize=32)   # 32 帧 ≈ 3s 缓冲，够 VAD 攒句
_out_q: queue.Queue = queue.Queue(maxsize=16)


def _infer_loop() -> None:
    """后台线程：取帧 → 按模式推理 → 结果写回输出队列。

    YOLO 在 startup 预加载（21MB）；整句识别器首次用到才建（TFNet 838MB）。
    整句模式额外做两件"让处理速率跟得上到达速率"的事：
      - 抽帧（feed_stride）：MediaPipe 单帧 ~60-90ms 比前端 10fps 慢，逐帧喂会让队列
        无界增长、结果越拖越旧；
      - 空闲兜底（idle_flush_s）：VAD 要"动→静 20 帧"才切句，用户说完就停/视频末尾
        没有这段静默时本句会永远攒着，故空闲够久就主动 flush。
    """
    pipe: Optional[RealtimePipeline] = None
    last_frame_ts = time.time()
    pending = 0
    n_consumed = n_skipped = n_flush = 0
    feed_ms: list[float] = []

    while True:
        try:
            frame_bgr = _in_q.get(timeout=IDLE_FLUSH_S / 2)
        except queue.Empty:
            frame_bgr = None
        now = time.time()

        if frame_bgr is None and _mode == "sentence" and _in_q.empty():
            pipe = _pipeline()
            if pending > 0 and now - last_frame_ts >= IDLE_FLUSH_S:
                try:
                    res = pipe.flush(
                        refine=_refine["on"] and bool(_refine["key"]),
                        api_key=_refine["key"],
                    )
                    if res is not None:
                        _emit(_sentence_msg(res))
                except Exception as exc:
                    _emit_error(f"{type(exc).__name__}: {exc}")
                n_flush += 1
                pending = 0
                last_frame_ts = now
                _drain_input()
            continue

        if frame_bgr is None:
            continue

        n_consumed += 1
        if _mode == "sentence" and FEED_STRIDE > 1 and n_consumed % FEED_STRIDE != 0:
            n_skipped += 1
            _in_q.task_done()
            continue

        last_frame_ts = time.time()
        try:
            if _mode == "sentence":
                pipe = _pipeline()
                t0 = time.perf_counter()
                res = pipe.feed(
                    frame_bgr,
                    refine=_refine["on"] and bool(_refine["key"]),
                    api_key=_refine["key"],
                )
                feed_ms.append((time.perf_counter() - t0) * 1000)
                if res is not None:
                    pending = 0
                    _emit(_sentence_msg(res))
                else:
                    pending += 1
            else:
                word, conf = _models["yolo"].infer(frame_bgr)
                if word is not None:
                    _emit({"type": "static_word", "word": word, "conf": conf,
                           "ts": int(time.time() * 1000)})
        except Exception as exc:  # 单帧失败不能让推理线程死掉
            _emit_error(f"{type(exc).__name__}: {exc}")
        finally:
            _in_q.task_done()

        if PERF_LOG_EVERY and feed_ms and len(feed_ms) >= PERF_LOG_EVERY:
            print(f"[perf] 已消费{n_consumed}帧 抽帧跳过{n_skipped} 兜底{n_flush}次 "
                  f"平均推理{sum(feed_ms)/len(feed_ms):.0f}ms 队列深度{_in_q.qsize()} "
                  f"模式={_mode}", flush=True)
            feed_ms.clear()


def _pipeline() -> RealtimePipeline:
    """取整句管道；首次调用顺带完成模型加载（惰性）。"""
    pipe: RealtimePipeline = _models["pipeline"]
    if not pipe.loaded:
        pipe.warmup()
    return pipe


def _sentence_msg(res: dict) -> dict:
    return {"type": "sentence", "words": res["words"], "refined": res["refined"],
            "ts": int(time.time() * 1000)}


def _drain_input() -> None:
    """空闲兜底 flush 后丢弃在途旧帧，避免它们接着污染下一句。"""
    while True:
        try:
            _in_q.get_nowait()
            _in_q.task_done()
        except queue.Empty:
            return


def _emit(msg: dict) -> None:
    """写入输出队列；积压时丢弃最旧的，保证下游消费到最新结果。"""
    try:
        _out_q.put_nowait(msg)
    except queue.Full:
        try:
            _out_q.get_nowait()
        except queue.Empty:
            pass
        try:
            _out_q.put_nowait(msg)
        except queue.Full:
            pass


_last_error = {"msg": "", "ts": 0.0}


def _emit_error(msg: str) -> None:
    """推理异常按内容+时间窗抑制，避免逐帧刷屏。"""
    now = time.time()
    if msg == _last_error["msg"] and now - _last_error["ts"] < 5.0:
        return
    _last_error.update(msg=msg, ts=now)
    _emit({"type": "error", "msg": f"推理失败: {msg}"})


# ---------------- 账号 / 会话 / 历史 API ----------------

SESSION_COOKIE = "rs_session"
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.\-\u4e00-\u9fff]{3,32}$")
LOGIN_MAX_FAILS = 5
LOGIN_WINDOW_S = 60.0
_login_fails: dict[str, list[float]] = {}


class RegisterIn(BaseModel):
    username: str
    password: str
    display_name: str = ""


class LoginIn(BaseModel):
    username: str
    password: str


class ProfileIn(BaseModel):
    display_name: str


class PasswordIn(BaseModel):
    current_password: str
    new_password: str


class HistoryIn(BaseModel):
    kind: str
    words: list[str] = Field(default_factory=list)
    refined: str = ""
    conf: Optional[float] = None
    ts: Optional[int] = None


def _validate_username(raw: str) -> str:
    username = (raw or "").strip()
    if not USERNAME_RE.fullmatch(username):
        raise HTTPException(400, detail="用户名需为 3-32 位中英文、数字或 _ . -")
    return username


def _validate_password(raw: str) -> str:
    if not isinstance(raw, str) or not (8 <= len(raw) <= 128):
        raise HTTPException(400, detail="密码长度需为 8-128 位")
    return raw


def _validate_display_name(raw: str, fallback: str) -> str:
    name = (raw or "").strip()
    if not name:
        return fallback
    if len(name) > 32:
        raise HTTPException(400, detail="显示名称不能超过 32 个字符")
    return name


def _session_days() -> int:
    try:
        return max(1, int(cfg("storage.session_days", 7)))
    except (TypeError, ValueError):
        return 7


def _cookie_secure(request: Request) -> bool:
    return request.url.scheme == "https" or os.environ.get("RS_COOKIE_SECURE") == "1"


def _set_session_cookie(response: JSONResponse, token: str, request: Request) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=_session_days() * 86400,
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(request),
        path="/",
    )


def _current_user(request: Request) -> Optional[dict]:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    return storage.get_user_by_session(token)


def _require_user(request: Request) -> dict:
    user = _current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="未登录或登录已过期")
    return user


def _login_key(request: Request, username: str) -> str:
    host = request.client.host if request.client else "unknown"
    return f"{host}:{username.lower()}"


def _check_login_allowed(key: str) -> None:
    now = time.time()
    recent = [t for t in _login_fails.get(key, []) if now - t < LOGIN_WINDOW_S]
    if recent:
        _login_fails[key] = recent
    else:
        _login_fails.pop(key, None)
    if len(recent) >= LOGIN_MAX_FAILS:
        raise HTTPException(429, detail="尝试过于频繁，请稍后再试")


def _record_login_failure(key: str) -> None:
    _login_fails.setdefault(key, []).append(time.time())


@app.post("/api/auth/register")
async def api_register(payload: RegisterIn, request: Request) -> JSONResponse:
    username = _validate_username(payload.username)
    password = _validate_password(payload.password)
    display_name = _validate_display_name(payload.display_name, username)
    user = storage.create_user(username, password, display_name)
    if user is None:
        raise HTTPException(status_code=409, detail="用户名已被注册")
    token = storage.create_session(user["id"], _session_days())
    resp = JSONResponse({"ok": True, "user": storage.public_user(user)})
    _set_session_cookie(resp, token, request)
    return resp


@app.post("/api/auth/login")
async def api_login(payload: LoginIn, request: Request) -> JSONResponse:
    username = payload.username.strip()
    key = _login_key(request, username)
    _check_login_allowed(key)
    user = storage.get_user_by_username(username)
    if user is None or not storage.verify_password(
        payload.password, user["password_salt"], user["password_hash"]
    ):
        _record_login_failure(key)
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    _login_fails.pop(key, None)
    token = storage.create_session(user["id"], _session_days())
    resp = JSONResponse({"ok": True, "user": storage.public_user(user)})
    _set_session_cookie(resp, token, request)
    return resp


@app.post("/api/auth/logout")
async def api_logout(request: Request) -> JSONResponse:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        storage.delete_session(token)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@app.get("/api/auth/me")
async def api_me(request: Request) -> dict:
    return {"user": _require_user(request)}


@app.post("/api/auth/profile")
async def api_profile(payload: ProfileIn, request: Request) -> dict:
    user = _require_user(request)
    display_name = _validate_display_name(payload.display_name, user["display_name"])
    updated = storage.update_display_name(user["id"], display_name)
    return {"ok": True, "user": updated}


@app.post("/api/auth/password")
async def api_password(payload: PasswordIn, request: Request) -> dict:
    user = _require_user(request)
    full = storage.get_user_by_username(user["username"])
    if full is None or not storage.verify_password(
        payload.current_password, full["password_salt"], full["password_hash"]
    ):
        raise HTTPException(status_code=400, detail="当前密码不正确")
    new_password = _validate_password(payload.new_password)
    storage.update_password(user["id"], new_password)
    token = request.cookies.get(SESSION_COOKIE, "")
    storage.delete_other_sessions(user["id"], token)
    return {"ok": True}


@app.get("/api/history")
async def api_list_history(request: Request, limit: int = 50) -> dict:
    user = _require_user(request)
    limit = max(1, min(int(limit), 200))
    return {"items": storage.list_history(user["id"], limit)}


@app.post("/api/history")
async def api_add_history(payload: HistoryIn, request: Request) -> dict:
    user = _require_user(request)
    kind = payload.kind.strip()
    if kind not in ("sentence", "static"):
        raise HTTPException(status_code=400, detail="kind 必须为 sentence 或 static")
    words = [str(w).strip()[:100] for w in payload.words if str(w).strip()][:50]
    refined = str(payload.refined or "").strip()[:500]
    conf = payload.conf
    if conf is not None:
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = None
    ts = payload.ts if payload.ts is not None else int(time.time() * 1000)
    item = storage.add_history(user["id"], kind, words, refined, conf, ts)
    return {"ok": True, "item": item}


@app.delete("/api/history/{item_id}")
async def api_delete_history(item_id: int, request: Request) -> dict:
    user = _require_user(request)
    if not storage.delete_history(user["id"], item_id):
        raise HTTPException(status_code=404, detail="记录不存在")
    return {"ok": True}


@app.delete("/api/history")
async def api_clear_history(request: Request) -> dict:
    user = _require_user(request)
    removed = storage.clear_history(user["id"])
    return {"ok": True, "removed": removed}


# ---------------- 媒体文件识别（图片 / 视频） ----------------

MEDIA_CAMERA_BUSY = "摄像头识别会话正在进行，请先停止后再上传文件"
MEDIA_TASK_BUSY = "媒体识别任务进行中，请稍后再试"


def _parse_bool(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw or "").strip().lower() in ("1", "true", "yes", "on")


def _media_http_error(exc: media.MediaError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


async def _read_upload_limited(upload: UploadFile, limit: int, detail: str) -> bytes:
    declared = getattr(upload, "size", None)
    if declared is not None and declared > limit:
        raise HTTPException(status_code=413, detail=detail)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=detail)
        chunks.append(chunk)
    return b"".join(chunks)


async def _save_upload_limited(
    upload: UploadFile, limit: int, detail: str, suffix: str
) -> str:
    declared = getattr(upload, "size", None)
    if declared is not None and declared > limit:
        raise HTTPException(status_code=413, detail=detail)
    fd, path = tempfile.mkstemp(prefix="rs_video_", suffix=suffix)
    total = 0
    try:
        with os.fdopen(fd, "wb") as fh:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail=detail)
                fh.write(chunk)
    except BaseException:
        media.cleanup_temp(path)
        raise
    if total == 0:
        media.cleanup_temp(path)
        raise HTTPException(status_code=400, detail="上传的文件为空")
    return path


@app.post("/api/media/image")
async def api_media_image(request: Request, file: UploadFile = File(...)) -> dict:
    user = _require_user(request)
    if _active_ws is not None:
        raise HTTPException(status_code=409, detail=MEDIA_CAMERA_BUSY)
    try:
        media.validate_image_meta(
            file.filename, file.content_type, getattr(file, "size", None)
        )
    except media.MediaError as exc:
        raise _media_http_error(exc)
    data = await _read_upload_limited(
        file, media.MAX_IMAGE_BYTES, "图片大小不能超过 10MB"
    )
    if _active_ws is not None:
        raise HTTPException(status_code=409, detail=MEDIA_CAMERA_BUSY)
    if not media.try_acquire_slot():
        raise HTTPException(status_code=409, detail=MEDIA_TASK_BUSY)
    try:
        if _models["yolo"] is None:
            raise HTTPException(status_code=503, detail="识别模型尚未加载完成，请稍后再试")
        result = await asyncio.to_thread(
            media.recognize_image, data, user["id"], _models["yolo"]
        )
    except media.MediaError as exc:
        raise _media_http_error(exc)
    except HTTPException:
        raise
    except Exception as exc:
        print(f"[media] 图片识别失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise HTTPException(status_code=500, detail="图片识别失败，请稍后重试")
    finally:
        media.release_slot()
    return result


@app.post("/api/media/video")
async def api_media_video(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("sentence"),
    refine: str = Form("0"),
    api_key: str = Form(""),
) -> dict:
    user = _require_user(request)
    if _active_ws is not None:
        raise HTTPException(status_code=409, detail=MEDIA_CAMERA_BUSY)
    if media.is_busy():
        raise HTTPException(status_code=409, detail=MEDIA_TASK_BUSY)
    if mode not in ("sentence", "static"):
        raise HTTPException(status_code=400, detail="mode 必须为 sentence 或 static")
    try:
        media.validate_video_meta(
            file.filename, file.content_type, getattr(file, "size", None)
        )
    except media.MediaError as exc:
        raise _media_http_error(exc)
    refine_on = _parse_bool(refine)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in media.VIDEO_EXTS:
        suffix = ".mp4"
    temp_path = await _save_upload_limited(
        file, media.MAX_VIDEO_BYTES, "视频大小不能超过 100MB", suffix
    )
    try:
        try:
            info = media.probe_video(temp_path)
        except media.MediaError as exc:
            raise _media_http_error(exc)
        if _active_ws is not None:
            raise HTTPException(status_code=409, detail=MEDIA_CAMERA_BUSY)
        if not media.try_acquire_slot():
            raise HTTPException(status_code=409, detail=MEDIA_TASK_BUSY)
        try:
            job_id = media.start_video_job(
                user_id=user["id"],
                temp_path=temp_path,
                mode=mode,
                refine=refine_on,
                api_key=api_key,
                duration=info["duration"],
                frame_count=info["frame_count"],
                fps=info["fps"],
                start_wall_ms=int(time.time() * 1000),
            )
        except media.MediaError as exc:
            media.release_slot()
            raise _media_http_error(exc)
        except Exception:
            media.release_slot()
            raise
    except BaseException:
        media.cleanup_temp(temp_path)
        raise
    return {"ok": True, "job_id": job_id}


@app.get("/api/media/video/{job_id}")
async def api_media_video_job(job_id: str, request: Request) -> dict:
    user = _require_user(request)
    job = media.get_job(job_id, user["id"])
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"ok": True, "job": job}


# ---------------- 页面路由（登录保护） ----------------

@app.get("/login")
async def login_page(request: Request):
    if _current_user(request) is not None:
        return RedirectResponse("/", status_code=303)
    return FileResponse(FRONTEND_DIR / "login.html")


@app.get("/history")
async def history_page(request: Request):
    if _current_user(request) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(FRONTEND_DIR / "history.html")


@app.get("/settings")
async def settings_page(request: Request):
    if _current_user(request) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(FRONTEND_DIR / "settings.html")


@app.get("/video")
async def video_page(request: Request):
    if _current_user(request) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(FRONTEND_DIR / "video.html")


@app.get("/image")
async def image_page(request: Request):
    if _current_user(request) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(FRONTEND_DIR / "image.html")


@app.on_event("startup")
async def _startup() -> None:
    storage.init_db()
    _models["yolo"] = StaticYOLO()
    _models["pipeline"] = RealtimePipeline(device="cuda:0", use_refine=False)
    threading.Thread(target=_infer_loop, name="recog-infer", daemon=True).start()
    print("[startup] YOLO 静态模型已加载；整句模型惰性加载（首个 sentence 帧触发）")


@app.get("/health")
async def health() -> JSONResponse:
    pipe: RealtimePipeline = _models["pipeline"]
    yolo: StaticYOLO = _models["yolo"]
    return JSONResponse(
        {
            "status": "ok" if yolo is not None else "loading",
            "static_loaded": yolo is not None,
            "classes": len(yolo.names) if yolo else 0,
            "sentence_loaded": bool(pipe and pipe.loaded),
            "mode": _mode,
            "refine": _refine["on"] and bool(_refine["key"]),
        }
    )


@app.get("/")
async def index(request: Request):
    if _current_user(request) is None:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(INDEX_HTML)


# 前端资源（app.css / app.js / vendor/）必须挂静态目录：只返回 index.html 的话
# 浏览器请求这些文件会全 404，页面变成无样式且不连 WS 的空壳。
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.websocket("/ws/recog")
async def ws_recog(ws: WebSocket) -> None:
    global _mode, _refine, _active_ws

    await ws.accept()
    token = ws.cookies.get(SESSION_COOKIE)
    if not token or storage.get_user_by_session(token) is None:
        await ws.send_json({"type": "error", "msg": "登录已失效，请重新登录"})
        await ws.close(code=4401)
        return
    # 推理线程 / VAD / 模式 / refine 都是进程级单会话状态：同一时间只允许一个 WS 占用，
    # 否则两个用户的帧会混进同一个识别器，输出会串号。
    if _active_ws is not None:
        await ws.send_json({"type": "error", "msg": "服务器当前正有识别会话在进行，请稍后再试"})
        await ws.close(code=4409)
        return
    if media.is_busy():
        await ws.send_json({"type": "error", "msg": "服务器当前正有识别会话在进行，请稍后再试"})
        await ws.close(code=4409)
        return
    _active_ws = ws
    pump_task: Optional[asyncio.Task] = None
    try:
        if _models["yolo"] is None:
            await ws.send_json({"type": "error", "msg": "model not loaded"})
            await ws.close(code=1013)
            return

        # 新会话从干净状态开始（否则上一会话的 VAD/防抖残留会串到这一句）
        _models["yolo"].reset()
        _models["pipeline"].reset()
        _mode = "sentence"
        _refine = {"on": bool(cfg("refine.enabled", False)), "key": os.environ.get("DSH_DS_KEY", "")}

        idle_timeout = float(cfg("static.frame_timeout_s", 2.0))

        async def _pump() -> None:
            """把推理结果从后台线程 queue 推给浏览器。

            queue.get 是阻塞调用，须丢进线程执行器，避免冻结 WS 事件循环。
            超时只在 static 模式清防抖状态——整句模式的静默期正是句末判定依据，不能重置。
            """
            while True:
                try:
                    msg = await asyncio.to_thread(_out_q.get, timeout=idle_timeout)
                except queue.Empty:
                    if _mode == "static":
                        _models["yolo"].reset()
                    continue
                try:
                    await ws.send_json(msg)
                except Exception:
                    return

        pump_task = asyncio.ensure_future(_pump())
        while True:
            raw = await ws.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            mtype = data.get("type")

            if mtype == "mode":
                if data.get("mode") in ("sentence", "static"):
                    _mode = data["mode"]
                continue

            if mtype == "config":
                _refine = {
                    "on": bool(data.get("refine")),
                    "key": str(data.get("api_key") or "") or os.environ.get("DSH_DS_KEY", ""),
                }
                continue

            if mtype != "frame":
                continue

            b64 = data.get("data", "")
            if not b64.startswith("data:image/"):
                continue
            try:
                jpg = base64.b64decode(b64.split(",", 1)[1])
            except (IndexError, ValueError):
                continue
            img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue

            # 惰性加载整句模型：阻塞本线程 ~10s，但 WS 与前端界面不受影响
            if _mode == "sentence" and not _models["pipeline"].loaded:
                await ws.send_json({"type": "error", "msg": "整句模型首次加载中（约 10 秒），请稍候…"})
                await asyncio.to_thread(_models["pipeline"].warmup)
                await ws.send_json({"type": "error", "msg": "整句模型已就绪"})

            try:
                _in_q.put_nowait(img)
            except queue.Full:
                # 输入积压：旧帧作废、新帧取代
                try:
                    _in_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    _in_q.put_nowait(img)
                except queue.Full:
                    pass
    except WebSocketDisconnect:
        pass
    finally:
        if pump_task is not None:
            pump_task.cancel()
        if _models["yolo"] is not None:
            _models["yolo"].reset()
        if _active_ws is ws:
            _active_ws = None


def _certs_ready() -> Optional[tuple[str, str]]:
    cert, key = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
    if cert.is_file() and key.is_file():
        return str(cert), str(key)
    return None


def main() -> None:
    import uvicorn

    no_https = "--no-https" in sys.argv or os.environ.get("NO_HTTPS") == "1"
    kwargs = {}
    if not no_https:
        ssl = _certs_ready()
        if ssl:
            kwargs.update(ssl_certfile=ssl[0], ssl_keyfile=ssl[1])
            print(f"[server] HTTPS enabled: {ssl[0]}")
        else:
            print("[server] certs/cert.pem + key.pem 缺失，退化为明文 HTTP（仅限本机调试）")
    else:
        print("[server] --no-https：明文 HTTP（仅限本机调试）")

    uvicorn.run("backend.main:app", host=DEFAULT_HOST, port=DEFAULT_PORT, **kwargs)


if __name__ == "__main__":
    main()
