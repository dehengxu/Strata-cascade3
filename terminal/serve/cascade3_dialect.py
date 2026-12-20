"""Cascade-3 (Nemotron-Labs-Cascade-3-30B-A3B) streaming dialect parser.

Cascade-3 writes:
- Reasoning inside ``<think>...</think>`` (enable_thinking is on by default).
- Tool calls inside ``<tool_call>...</tool_call>`` wrapping ``<function=NAME>``
  and ``<parameter=KEY>VALUE</parameter>`` elements.

``Cascade3Dialect.feed_channels()`` splits streamed text into typed chunks:
``("reasoning", text)`` and ``("content", text)``.  A complete tool call is
held until ``</tool_call>`` arrives and emitted as a ``("content", text)``
chunk in the same markup form.  Inside ``<think>...</think>``, ``<tool_call>``
is treated as ordinary reasoning text and never opens a tool call or swallows
the closing ``</think>``.

``parse_tool_call()`` extracts ``(name, arguments_dict)`` from one complete
``<tool_call>...</tool_call>`` block (or returns ``None`` if malformed).
"""
from __future__ import annotations

import json
import re

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"

_TEXT_TAGS = (THINK_OPEN, TOOL_OPEN)
_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)

MAX_CALL_CHARS = 4 * 1024 * 1024


def _partial_at(buf: str, tags: tuple[str, ...]) -> int:
    """Index where the tail of *buf* is a proper prefix of any tag in *tags*, else -1."""
    max_len = max(len(t) for t in tags)
    start = max(0, len(buf) - max_len + 1)
    j = buf.find("<", start)
    while j >= 0:
        tail = buf[j:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return j
        j = buf.find("<", j + 1)
    return -1


def _earliest(buf: str, tags: tuple[str, ...]) -> tuple[int, str | None]:
    best, which = -1, None
    for tag in tags:
        idx = buf.find(tag)
        if idx >= 0 and (best < 0 or idx < best):
            best, which = idx, tag
    return best, which


def _coerce_param(raw: str):
    """Best-effort JSON parse for parameter values, falling back to plain text."""
    text = raw.strip()
    if not text:
        return ""
    if text[0] in '{["' or text in ("true", "false", "null"):
        try:
            return json.loads(text)
        except ValueError:
            return raw
    return raw


def parse_tool_call(block: str) -> tuple[str, dict] | None:
    """Parse one ``<tool_call>...</tool_call>`` block into ``(name, args_dict)``.

    Returns ``None`` when no valid ``<function=NAME>...</function>`` block is found.
    """
    inner = block
    if inner.startswith(TOOL_OPEN):
        inner = inner[len(TOOL_OPEN):]
    if inner.endswith(TOOL_CLOSE):
        inner = inner[:-len(TOOL_CLOSE)]
    m = _FUNC_RE.search(inner)
    if not m:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    body = m.group(2)
    args: dict = {}
    for pm in _PARAM_RE.finditer(body):
        key = pm.group(1).strip()
        if key:
            args[key] = _coerce_param(pm.group(2))
    return name, args


class Cascade3Dialect:
    """Stateful streaming channel splitter for Cascade-3 replies (one per reply)."""

    def __init__(self, *, max_call_chars: int = MAX_CALL_CHARS):
        self.state = "text"  # text | think | tool_call
        self.buf = ""
        self.calls = 0
        self.max_call_chars = max_call_chars

    @property
    def in_think(self) -> bool:
        return self.state == "think"

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        """Consume a delta and emit ``(channel, chunk)`` pairs."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while self._step(out, final):
            pass
        if final and self.buf:
            channel = "reasoning" if self.state == "think" else "content"
            out.append((channel, self.buf))
            self.buf = ""
            self.state = "text"
        return out

    def _emit(self, out: list[tuple[str, str]], channel: str, chunk: str) -> None:
        if chunk:
            out.append((channel, chunk))

    def _step(self, out: list[tuple[str, str]], final: bool) -> bool:
        if not self.buf:
            return False

        if self.state == "text":
            idx, tag = _earliest(self.buf, _TEXT_TAGS)
            if idx >= 0:
                self._emit(out, "content", self.buf[:idx])
                if tag == THINK_OPEN:
                    self.buf = self.buf[idx + len(THINK_OPEN):]
                    self.state = "think"
                else:
                    self.buf = self.buf[idx:]
                    self.state = "tool_call"
                return True
            if final:
                self._emit(out, "content", self.buf)
                self.buf = ""
                return False
            cut = _partial_at(self.buf, _TEXT_TAGS)
            if cut >= 0:
                self._emit(out, "content", self.buf[:cut])
                self.buf = self.buf[cut:]
            else:
                self._emit(out, "content", self.buf)
                self.buf = ""
            return False

        if self.state == "think":
            idx = self.buf.find(THINK_CLOSE)
            if idx >= 0:
                self._emit(out, "reasoning", self.buf[:idx])
                self.buf = self.buf[idx + len(THINK_CLOSE):]
                self.state = "text"
                return True
            if final:
                self._emit(out, "reasoning", self.buf)
                self.buf = ""
                return False
            cut = _partial_at(self.buf, (THINK_CLOSE,))
            if cut >= 0:
                self._emit(out, "reasoning", self.buf[:cut])
                self.buf = self.buf[cut:]
            else:
                self._emit(out, "reasoning", self.buf)
                self.buf = ""
            return False

        # state == "tool_call"
        end_idx = self.buf.find(TOOL_CLOSE, len(TOOL_OPEN))
        if end_idx >= 0:
            end = end_idx + len(TOOL_CLOSE)
            self._emit(out, "content", self.buf[:end])
            self.buf = self.buf[end:]
            self.calls += 1
            self.state = "text"
            return True
        if len(self.buf) > self.max_call_chars or final:
            self._emit(out, "content", self.buf)
            self.buf = ""
            self.state = "text"
            return False
        return False


def truncate_history_thinking(messages: list[dict]) -> list[dict]:
    """Return a shallow copy of assistant messages with ``<think>...</think>`` stripped."""
    pattern = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
    out: list[dict] = []
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str):
            cleaned = pattern.sub("", msg["content"])
            out.append({**msg, "content": cleaned})
        else:
            out.append(msg)
    return out
