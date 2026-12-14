"""无声之眼 — 账号、会话与识别历史存储（SQLite，Python 标准库）。

安全约定：
- 密码只存 PBKDF2-HMAC-SHA256 摘要 + 每用户随机盐，不存明文；
- 会话只存 token 的 SHA-256，Cookie 里才是 token 本体；
- 所有查询都带 user_id 约束，用户之间不可互相读取/删除历史；
- 数据库文件默认 data/app.db（可被 config.yaml 的 storage.db_path 覆盖，也可用环境变量
  RS_DB_PATH 临时指定，便于离线测试），已加入 .gitignore。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from inference.runtime_config import ROOT, cfg

PBKDF2_ITERATIONS = 310_000


def db_path() -> Path:
    override = os.environ.get("RS_DB_PATH")
    raw = override if override else str(cfg("storage.db_path", "data/app.db"))
    p = Path(raw)
    if not p.is_absolute():
        p = ROOT / p
    return p


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,
                words_json TEXT NOT NULL,
                refined_text TEXT NOT NULL DEFAULT '',
                conf REAL,
                ts INTEGER,
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_history_user ON history(user_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
            """
        )


def _now() -> int:
    return int(time.time())


# ---------- 密码 ----------

def hash_password(password: str) -> tuple[str, str]:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return salt.hex(), digest.hex()


def verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    try:
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return hmac.compare_digest(digest.hex(), hash_hex)


# ---------- 用户 ----------

def public_user(user: dict) -> dict:
    return {
        "id": user["id"],
        "username": user["username"],
        "display_name": user["display_name"],
        "created_at": user["created_at"],
    }


def get_user_by_username(username: str) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT id, username, display_name, password_salt, password_hash, created_at "
            "FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT id, username, display_name, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def create_user(username: str, password: str, display_name: str) -> dict | None:
    salt, digest = hash_password(password)
    try:
        with closing(_connect()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO users (username, display_name, password_salt, password_hash, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (username, display_name, salt, digest, _now()),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        return None
    return get_user_by_id(user_id)


def update_display_name(user_id: int, display_name: str) -> dict | None:
    with closing(_connect()) as conn, conn:
        conn.execute("UPDATE users SET display_name = ? WHERE id = ?", (display_name, user_id))
    return get_user_by_id(user_id)


def update_password(user_id: int, password: str) -> None:
    salt, digest = hash_password(password)
    with closing(_connect()) as conn, conn:
        conn.execute(
            "UPDATE users SET password_salt = ?, password_hash = ? WHERE id = ?",
            (salt, digest, user_id),
        )


# ---------- 会话 ----------

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_session(user_id: int, days: int) -> str:
    token = secrets.token_urlsafe(32)
    now = _now()
    expires = now + days * 86400
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_token_hash(token), user_id, now, expires),
        )
    return token


def get_user_by_session(token: str) -> dict | None:
    if not token:
        return None
    now = _now()
    with closing(_connect()) as conn, conn:
        row = conn.execute(
            "SELECT u.id, u.username, u.display_name, u.created_at "
            "FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.expires_at > ?",
            (_token_hash(token), now),
        ).fetchone()
    return dict(row) if row else None


def delete_session(token: str) -> None:
    if not token:
        return
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def delete_other_sessions(user_id: int, keep_token: str) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            "DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
            (user_id, _token_hash(keep_token)),
        )


# ---------- 识别历史 ----------

def _history_row(row: sqlite3.Row) -> dict:
    try:
        words = json.loads(row["words_json"])
        if not isinstance(words, list):
            words = []
    except (TypeError, ValueError):
        words = []
    return {
        "id": row["id"],
        "kind": row["kind"],
        "words": words,
        "refined": row["refined_text"],
        "conf": row["conf"],
        "ts": row["ts"],
        "created_at": row["created_at"],
    }


def add_history(
    user_id: int,
    kind: str,
    words: list[str],
    refined: str,
    conf: float | None,
    ts: int | None,
) -> dict:
    now = _now()
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO history (user_id, kind, words_json, refined_text, conf, ts, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, kind, json.dumps(words, ensure_ascii=False), refined, conf, ts, now),
        )
        item_id = cur.lastrowid
    return {
        "id": item_id,
        "kind": kind,
        "words": words,
        "refined": refined,
        "conf": conf,
        "ts": ts,
        "created_at": now,
    }


def list_history(user_id: int, limit: int = 50) -> list[dict]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT id, kind, words_json, refined_text, conf, ts, created_at "
            "FROM history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [_history_row(r) for r in rows]


def delete_history(user_id: int, item_id: int) -> bool:
    with closing(_connect()) as conn, conn:
        cur = conn.execute(
            "DELETE FROM history WHERE user_id = ? AND id = ?", (user_id, item_id)
        )
    return cur.rowcount > 0


def clear_history(user_id: int) -> int:
    with closing(_connect()) as conn, conn:
        cur = conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
    return cur.rowcount


init_db()
