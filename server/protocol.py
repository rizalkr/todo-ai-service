"""Stdlib-only protocol helpers for Workloop Multi-LoRA FastAPI server.

Kept free of GPU/FastAPI imports so unit tests can verify adapter parsing,
auth verification, Qwen2.5 message normalization, and SSE `<tool_call>`
prefix suppression in lightweight Python environments.
"""

from __future__ import annotations

import hmac
import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal

TOOL_CALL_PATTERN = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
TOOL_PREFIX_TRIGGER = "<tool_call>"


def parse_adapter_specs(
    adapters_env: str,
    fallback_path: Path | None,
    default_name: str = "workloop",
) -> dict[str, Path]:
    """Parse `name=/path,name2=/path2` adapter registry specs into `{name: Path}`."""
    specs: dict[str, Path] = {}
    raw = (adapters_env or "").strip()
    if raw:
        for entry in raw.split(","):
            item = entry.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"Invalid LORA_ADAPTERS entry {item!r}; expected 'name=/path'")
            name, path_str = item.split("=", 1)
            name = name.strip()
            path_str = path_str.strip()
            if not name or not path_str:
                raise ValueError(f"Invalid LORA_ADAPTERS entry {item!r}; empty name or path")
            specs[name] = Path(path_str)
        return specs

    if fallback_path is not None:
        specs[default_name] = fallback_path
    return specs


def extract_api_key(x_api_key: str | None, authorization: str | None) -> str | None:
    """Extract API secret from `X-API-Key` or `Authorization: Bearer <token>`."""
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization:
        auth = authorization.strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            if token:
                return token
    return None


def is_valid_api_key(provided: str | None, expected: str) -> bool:
    """Constant-time verification of API key when an expected key is configured."""
    expected_clean = (expected or "").strip()
    if not expected_clean:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.strip(), expected_clean)


def parse_tool_calls(raw_text: str) -> list[dict[str, Any]]:
    """Extract Qwen2.5 `<tool_call>{...}</tool_call>` blocks into OpenAI-style calls."""
    parsed_calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_PATTERN.finditer(raw_text or ""):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue

        name = payload.get("name")
        arguments = payload.get("arguments", {})
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}

        parsed_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": arguments,
                },
            }
        )
    return parsed_calls


def strip_tool_call_blocks(raw_text: str) -> str:
    """Remove `<tool_call>...</tool_call>` blocks from assistant prose."""
    return TOOL_CALL_PATTERN.sub("", raw_text or "").strip()


def normalize_messages_for_qwen(
    messages: list[dict[str, Any]],
    default_system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize chat messages so Qwen2.5 `apply_chat_template` matches SFT training.

    - Prepends `default_system_prompt` when provided and no `system` turn exists.
    - Converts `tool_calls[].function.arguments` strings to `dict` (Qwen's Jinja template
      applies `| tojson`, so string arguments would be double-escaped).
    - Serializes non-string `tool` message content to JSON strings.
    """
    normalized: list[dict[str, Any]] = []
    has_system = any(m.get("role") == "system" for m in messages)
    if not has_system and default_system_prompt:
        normalized.append({"role": "system", "content": default_system_prompt})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        entry: dict[str, Any] = {"role": role}

        if role == "tool":
            if msg.get("name"):
                entry["name"] = str(msg["name"])
            if isinstance(content, (dict, list)):
                entry["content"] = json.dumps(content, ensure_ascii=False)
            else:
                entry["content"] = "" if content is None else str(content)
            normalized.append(entry)
            continue

        entry["content"] = "" if content is None else str(content)

        if role == "assistant" and msg.get("tool_calls"):
            clean_calls: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                clean_calls.append(
                    {
                        "type": "function",
                        "function": {"name": name.strip(), "arguments": args},
                    }
                )
            if clean_calls:
                entry["tool_calls"] = clean_calls

        normalized.append(entry)

    return normalized


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a single Server-Sent Events frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ToolCallPrefixFilter:
    """Stream-prefix state machine that suppresses `<tool_call>` XML during SSE streaming."""

    def __init__(self) -> None:
        self.mode: Literal["detecting", "text", "tool_call"] = "detecting"
        self._pending_buffer = ""

    def push(self, chunk: str) -> list[str]:
        """Process one streamed token chunk and return safe prose deltas to emit."""
        if not chunk:
            return []

        if self.mode == "text":
            return [chunk]
        if self.mode == "tool_call":
            return []

        self._pending_buffer += chunk
        stripped = self._pending_buffer.lstrip()
        if not stripped:
            return []
        if stripped.startswith(TOOL_PREFIX_TRIGGER):
            self.mode = "tool_call"
            self._pending_buffer = ""
            return []
        if TOOL_PREFIX_TRIGGER.startswith(stripped):
            return []

        self.mode = "text"
        flushed = self._pending_buffer
        self._pending_buffer = ""
        return [flushed]

    def flush(self, raw_output: str) -> tuple[list[str], list[dict[str, Any]]]:
        """Finalize stream state at EOF, returning `(fallback_deltas, parsed_tool_calls)`."""
        tool_calls = parse_tool_calls(raw_output)
        if tool_calls:
            self.mode = "tool_call"
            self._pending_buffer = ""
            return [], tool_calls

        deltas: list[str] = []
        if self.mode == "detecting" and self._pending_buffer:
            self.mode = "text"
            deltas.append(self._pending_buffer)
            self._pending_buffer = ""
        elif self.mode == "tool_call" and raw_output:
            # Malformed `<tool_call>` XML without valid JSON falls back to plain text.
            deltas.append(raw_output)
        return deltas, []
