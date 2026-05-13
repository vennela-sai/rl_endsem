from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv
from requests.exceptions import ConnectionError, ReadTimeout, Timeout


@dataclass(frozen=True)
class AikipediaConfig:
    user_id: str
    chat_url: str = "https://backend.aikipedia.workers.dev/chat"
    timeout_s: float = 90.0


def load_aikipedia_config() -> AikipediaConfig:
    load_dotenv(override=False)
    user_id = os.getenv("AIKIPEDIA_USER_ID", "").strip()
    if not user_id:
        raise RuntimeError("Missing AIKIPEDIA_USER_ID in environment (.env).")
    chat_url = os.getenv("AIKIPEDIA_CHAT_URL", "").strip() or "https://backend.aikipedia.workers.dev/chat"
    raw_to = os.getenv("AIKIPEDIA_TIMEOUT_S", "").strip()
    timeout_s = float(raw_to) if raw_to else 90.0
    return AikipediaConfig(user_id=user_id, chat_url=chat_url, timeout_s=timeout_s)


def aikipedia_chat(
    *,
    cfg: AikipediaConfig,
    system: str,
    user: str,
    model: str = "qwen2.5-coder",
    temperature: float = 0.2,
    max_message_chars: int = 12_000,
    retries: int = 3,
) -> str:
    # Aikipedia endpoint expects a single "message" (not OpenAI-style "messages").
    # We embed the system prompt at the top for consistent behavior.
    message = f"[SYSTEM]\n{system}\n\n[USER]\n{user}"
    if len(message) > max_message_chars:
        # Keep the tail (usually includes the task + constraints).
        message = message[-max_message_chars:]
    payload_message: Dict[str, Any] = {
        "user_id": cfg.user_id,
        "model": model,
        "message": message,
        "Message": message,
        "temperature": temperature,
    }
    last_err: str | None = None
    r: requests.Response | None = None
    for attempt in range(retries):
        try:
            r = requests.post(cfg.chat_url, json=payload_message, timeout=cfg.timeout_s)
            if r.status_code == 400:
                # Fallback to messages schema for compatibility with alternate deployments.
                payload_messages: Dict[str, Any] = {
                    "user_id": cfg.user_id,
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "temperature": temperature,
                }
                r = requests.post(cfg.chat_url, json=payload_messages, timeout=cfg.timeout_s)
            if 200 <= r.status_code < 300:
                break
            last_err = f"HTTP {r.status_code}: {r.text[:500]}"
            if r.status_code >= 500 and attempt < retries - 1:
                time.sleep(1.0 * (2**attempt))
                continue
            r.raise_for_status()
        except (ReadTimeout, Timeout, ConnectionError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries - 1:
                time.sleep(1.0 * (2**attempt))
                continue
            raise
    if r is None or not (200 <= r.status_code < 300):
        raise requests.HTTPError(last_err or "Aikipedia request failed")
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"content": r.text}
    # Accept a few common shapes.
    if isinstance(data, dict):
        if "response" in data and isinstance(data["response"], str):
            return data["response"]
        if "content" in data and isinstance(data["content"], str):
            return data["content"]
        if "message" in data and isinstance(data["message"], dict) and "content" in data["message"]:
            return str(data["message"]["content"])
        if "choices" in data and data["choices"]:
            choice = data["choices"][0]
            if isinstance(choice, dict):
                msg = choice.get("message")
                if isinstance(msg, dict) and "content" in msg:
                    return str(msg["content"])
    return str(data)

