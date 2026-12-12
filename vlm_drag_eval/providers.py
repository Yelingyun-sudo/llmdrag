"""VLM API adapters over plain httpx (no vendor SDK dependency).

Two wire protocols cover every mainstream platform:

  openai_compatible  POST {base_url}/chat/completions
      OpenAI, DeepSeek, DashScope (Qwen-VL), Zhipu GLM, SiliconFlow,
      OpenRouter, api.openai-proxy.org, local vLLM ...
  anthropic          POST {base_url}/v1/messages
      Claude series.

Internal message format (provider-agnostic):

  [{"role": "system",    "content": "...."},
   {"role": "user",      "content": [
        {"type": "image", "b64": "...", "mime": "image/png", "w": 1920, "h": 1080},
        {"type": "text",  "text": "...."}]},
   {"role": "assistant", "content": "raw previous reply (for corrective retry)"}]
"""

from __future__ import annotations

import base64
import io
import json
import random
import time

import httpx

RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}
_last_request_ts = 0.0


class APIFailure(Exception):
    """Raised after all retries are exhausted (message carries the last error)."""


def _respect_interval(interval_s: float) -> None:
    global _last_request_ts
    if interval_s > 0 and _last_request_ts > 0:
        wait = interval_s - (time.time() - _last_request_ts)
        if wait > 0:
            time.sleep(wait)
    _last_request_ts = time.time()


def encode_image(png_bytes: bytes, max_edge: int | None) -> tuple[str, int, int]:
    """Return (base64, sent_w, sent_h). Resizes only when max_edge is set."""
    from PIL import Image

    with Image.open(io.BytesIO(png_bytes)) as im:
        w, h = im.size
        if max_edge and max(w, h) > max_edge:
            scale = max_edge / max(w, h)
            nw, nh = round(w * scale), round(h * scale)
            im = im.convert("RGB").resize((nw, nh), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            return base64.b64encode(buf.getvalue()).decode(), nw, nh
        return base64.b64encode(png_bytes).decode(), w, h


def _to_openai_messages(messages: list) -> list:
    out = []
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        parts = []
        for c in content:
            if c["type"] == "image":
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{c['mime']};base64,{c['b64']}"},
                })
            else:
                parts.append({"type": "text", "text": c["text"]})
        out.append({"role": role, "content": parts})
    return out


def _to_anthropic_body(entry: dict, messages: list) -> dict:
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    convo = []
    for m in messages:
        if m["role"] == "system":
            continue
        content = m["content"]
        if isinstance(content, str):
            convo.append({"role": m["role"], "content": [{"type": "text", "text": content}]})
            continue
        blocks = []
        for c in content:
            if c["type"] == "image":
                blocks.append({
                    "type": "image",
                    "source": {"type": "base64", "media_type": c["mime"], "data": c["b64"]},
                })
            else:
                blocks.append({"type": "text", "text": c["text"]})
        convo.append({"role": m["role"], "content": blocks})
    body = {
        "model": entry["model"],
        "max_tokens": int(entry.get("max_tokens", 1024)),
        "messages": convo,
    }
    if system:
        body["system"] = system
    if entry.get("temperature") is not None:
        body["temperature"] = float(entry["temperature"])
    return body


def _extract_openai_text(resp_json: dict) -> tuple[str, dict]:
    choice = (resp_json.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):  # some proxies return content parts
        content = "".join(
            p.get("text", "") for p in content if isinstance(p, dict)
        )
    if not str(content or "").strip():
        # DeepSeek-style reasoning models can leave `content` empty and put
        # everything in `reasoning_content` (e.g. when truncated mid-thought)
        content = msg.get("reasoning_content") or ""
    usage = resp_json.get("usage") or {}
    return str(content or ""), usage


def _extract_anthropic_text(resp_json: dict) -> tuple[str, dict]:
    content = resp_json.get("content") or []
    text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
    u = resp_json.get("usage") or {}
    usage = {
        "prompt_tokens": u.get("input_tokens"),
        "completion_tokens": u.get("output_tokens"),
    }
    return text, usage


def chat(entry: dict, messages: list, api_key: str | None,
         request_interval_s: float = 0.5) -> dict:
    """Send one chat request; returns {"text", "usage", "latency_s"}.

    Retries transient failures (timeouts, 429/5xx) with exponential backoff;
    raises APIFailure otherwise. 400-class errors fail fast.
    """
    provider = entry.get("provider", "openai_compatible")
    base = str(entry["base_url"]).rstrip("/")

    if provider == "openai_compatible":
        url, body = base + "/chat/completions", {
            "model": entry["model"],
            "messages": _to_openai_messages(messages),
        }
        if entry.get("temperature") is not None:
            body["temperature"] = float(entry["temperature"])
        if entry.get("max_tokens"):
            body["max_tokens"] = int(entry["max_tokens"])
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        extract = _extract_openai_text
    elif provider == "anthropic":
        url = base + "/v1/messages"
        body = _to_anthropic_body(entry, messages)
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": entry.get("anthropic_version", "2023-06-01"),
        }
        if api_key:
            headers["x-api-key"] = api_key
        extract = _extract_anthropic_text
    else:
        raise ValueError(f"unknown provider: {provider}")

    timeout = float(entry.get("timeout_s", 180))
    attempts = int(entry.get("max_attempts", 4))
    last_err = "no attempt made"

    for attempt in range(1, attempts + 1):
        _respect_interval(request_interval_s)
        t0 = time.time()
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers,
                                   content=json.dumps(body).encode("utf-8"))
            latency = time.time() - t0
            if resp.status_code in RETRY_STATUS:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                retry_after = resp.headers.get("retry-after")
                sleep_s = float(retry_after) if retry_after and retry_after.replace('.', '', 1).isdigit() else 2.0 * (2 ** (attempt - 1)) + random.random()
                time.sleep(min(sleep_s, 60))
                continue
            if resp.status_code >= 400:
                raise APIFailure(
                    f"HTTP {resp.status_code} (no retry): {resp.text[:500]}"
                )
            data = resp.json()
            text, usage = extract(data)
            return {
                "text": text,
                "usage": usage or {},
                "latency_s": round(latency, 2),
                "status_code": resp.status_code,
            }
        except APIFailure:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < attempts:
                time.sleep(2.0 * (2 ** (attempt - 1)) + random.random())
        except (ValueError, KeyError) as e:  # malformed response JSON
            last_err = f"malformed response: {e}"
            if attempt < attempts:
                time.sleep(2.0)

    raise APIFailure(f"all {attempts} attempts failed — {last_err}")
