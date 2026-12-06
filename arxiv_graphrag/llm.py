"""Minimal client for a local LLM served by Ollama."""

from __future__ import annotations

import json
import re

import requests

from . import config


class LLMError(RuntimeError):
    pass


def chat(
    messages: list[dict],
    *,
    json_mode: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    model: str | None = None,
) -> str:
    payload = {
        "model": model or config.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,  # skip the reasoning trace on thinking models; we want direct answers
        "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        "keep_alive": "30m",
    }
    if json_mode:
        payload["format"] = "json"
    try:
        r = requests.post(f"{config.OLLAMA_HOST}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
    except requests.RequestException as exc:
        raise LLMError(
            f"Could not reach Ollama at {config.OLLAMA_HOST} with model {payload['model']}. "
            "Start Ollama and pull the model (ollama pull <model>)."
        ) from exc
    content = r.json()["message"]["content"]
    # Some models still wrap output in <think>...</think>; drop it.
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()


def chat_json(messages: list[dict], **kwargs) -> dict:
    text = chat(messages, json_mode=True, **kwargs)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise LLMError(f"model did not return JSON: {text[:200]}")
        return json.loads(m.group(0))
