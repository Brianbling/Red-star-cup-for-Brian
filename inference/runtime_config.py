"""运行期配置加载（config.yaml）+ 项目路径推导。

为什么需要：backend / inference / start_server 都以不同 cwd 启动，
相对路径各自解析会漂移。统一从"本文件所在目录的上一级"推导项目根，
再用它解析 config.yaml 里的相对路径。

`cfg("sentence.vad.motion_mult", 2.5)` 取值；config.yaml 缺失或键不存在时
回落到调用方给的默认值，便于离线脚本单独运行。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load() -> dict:
    path = Path(os.environ.get("REDSTAR_CONFIG", CONFIG_PATH))
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def cfg(dotted: str, default: Any = None) -> Any:
    """按点分路径取值，例：cfg("sentence.vad.silence_frames", 20)。"""
    node: Any = load()
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return default if node is None else node


def path(dotted: str, default: Any = None) -> Path:
    """取路径值并解析成绝对路径（相对路径按项目根解析）。"""
    value = cfg(dotted, default)
    if value is None:
        raise KeyError(f"config.yaml 缺少路径配置: {dotted}")
    p = Path(str(value))
    return p if p.is_absolute() else ROOT / p
