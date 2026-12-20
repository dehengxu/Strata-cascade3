"""Unit tests for terminal/serve/cascade3_dialect.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cascade3_dialect as c3d


def _collect(chunks: list[str]) -> tuple[str, str, int]:
    d = c3d.Cascade3Dialect()
    reasoning: list[str] = []
    content: list[str] = []
    for chunk in chunks:
        for ch, text in d.feed_channels(chunk):
            if ch == "reasoning":
                reasoning.append(text)
            else:
                content.append(text)
    for ch, text in d.feed_channels("", final=True):
        if ch == "reasoning":
            reasoning.append(text)
        else:
            content.append(text)
    return "".join(reasoning), "".join(content), d.calls


def test_plain_text():
    r, c, calls = _collect(["Hello ", "world!"])
    assert r == ""
    assert c == "Hello world!"
    assert calls == 0


def test_reasoning_and_content():
    r, c, calls = _collect(["<think>step 1\nstep 2</think>Final answer."])
    assert r == "step 1\nstep 2"
    assert c == "Final answer."
    assert calls == 0


def test_reasoning_split_across_tag_boundaries():
    text = "<think>reasoning text</think>answer text"
    chunks = list(text)  # 1 character per delta
    r, c, calls = _collect(chunks)
    assert r == "reasoning text"
    assert c == "answer text"
    assert calls == 0


def test_tool_call_inside_think_stays_reasoning():
    text = "<think>maybe <tool_call><function=foo></function></tool_call>?</think>done"
    r, c, calls = _collect([text])
    assert r == "maybe <tool_call><function=foo></function></tool_call>?"
    assert c == "done"
    assert calls == 0


def test_single_tool_call_and_parse():
    block = (
        "<tool_call>"
        "<function=get_weather>"
        "<parameter=city>Paris</parameter>"
        "<parameter=days>{\"n\": 3}</parameter>"
        "</function>"
        "</tool_call>"
    )
    r, c, calls = _collect(["<think>check</think>", block])
    assert r == "check"
    assert c == block
    assert calls == 1
    parsed = c3d.parse_tool_call(c)
    assert parsed == ("get_weather", {"city": "Paris", "days": {"n": 3}})


def test_multiple_tool_calls_streamed_char_by_char():
    c1 = "<tool_call><function=a><parameter=x>1</parameter></function></tool_call>"
    c2 = "<tool_call><function=b><parameter=y>true</parameter></function></tool_call>"
    full = f"Lead {c1} mid {c2} tail"
    r, c, calls = _collect(list(full))
    assert r == ""
    assert c == full
    assert calls == 2
    assert c3d.parse_tool_call(c1) == ("a", {"x": "1"})
    assert c3d.parse_tool_call(c2) == ("b", {"y": True})


def test_unclosed_think_flushes_at_final():
    r, c, calls = _collect(["<think>still thinking"])
    assert r == "still thinking"
    assert c == ""
    assert calls == 0


def test_parse_malformed_tool_call_returns_none():
    assert c3d.parse_tool_call("<tool_call>not a function</tool_call>") is None


def test_truncate_history_thinking():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "<think>secret</think>\nhello"},
        {"role": "user", "content": "<think>keep user text</think>"},
    ]
    out = c3d.truncate_history_thinking(msgs)
    assert out[0]["content"] == "hi"
    assert out[1]["content"] == "hello"
    assert out[2]["content"] == "<think>keep user text</think>"
