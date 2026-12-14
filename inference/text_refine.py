"""DeepSeek 文本修正：把手语识别的词序列还原成通顺中文。

手语识别输出是词序列（可能语序乱、含重复/漏词、近形误识），
DeepSeek 将其改写为一句自然通顺的中文句子。用于"取巧实时化"管道的后处理。

注意：需要网络访问 api.deepseek.com。可通过环境变量 DSH_DS_KEY 或 __init__ 传入 key。
"""

from __future__ import annotations

import json
import os
import urllib.request

DEFAULT_KEY = os.environ.get("DSH_DS_KEY", "")
DEFAULT_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"

_SYSTEM_PROMPT = (
    "你是手语翻译后处理助手。用户给出一句手语识别得到的词序列，"
    "可能语序颠倒、含重复或遗漏词。请把它还原成一句通顺自然的中文句子。"
    "只输出这一句中文，不要解释、不要加引号或标号。"
)


def _build_body(words: str, model: str, max_tokens: int, temperature: float) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"词序列：{words}"},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }


def refine_text(
    words: str,
    api_key: str = DEFAULT_KEY,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 60,
    temperature: float = 0.3,
) -> str:
    """把词序列改写成通顺中文。失败时返回原词序列（降级不卡流程）。"""
    if not api_key:
        return words
    body = _build_body(words, model, max_tokens, temperature)
    req = urllib.request.Request(
        DEFAULT_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        content = data["choices"][0]["message"]["content"].strip()
        return content or words
    except Exception:
        return words  # 降级：网络失败返回原始词序列


if __name__ == "__main__":
    # 冒烟自检
    for w in ["上班 时间 固定 是 是", "课 时间 长 最长 是"]:
        print(f"'{w}' -> '{refine_text(w)}'")
