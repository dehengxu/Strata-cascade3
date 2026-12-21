"""Unit tests for terminal/serve/cascade3_kind.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cascade3_kind as c3k


def test_stop_and_special_tokens():
    assert c3k.BOS_TOKEN_ID == 1
    assert list(c3k.EOS_TOKEN_IDS) == [2, 11]
    assert c3k.PAD_TOKEN_ID == 0


def test_is_cascade3():
    assert c3k.is_cascade3({"arch": "nemotron_h_moe"})
    assert c3k.is_cascade3({"arch": "nemotron_h"})
    assert c3k.is_cascade3({"exe": "component:strata-cascade3"})
    assert c3k.is_cascade3({"exe": "/opt/strata/strata-cascade3"})
    assert c3k.is_cascade3({"exe": r"C:\Strata\strata-cascade3.exe"})
    assert not c3k.is_cascade3({"arch": "nemochonk"})
    assert not c3k.is_cascade3(None)


def test_engine_args_strips_serve():
    # --serve is put first by the caller (server.py's StrataEngine spawn): the kind returns the
    # config's args without it, whether the config stores it (setup writes it via
    # cascade3_fit.engine_args) or not.
    assert c3k.engine_args({"args": ["--serve", "--pack", "/m/x.c3q", "--ctx", "4096"]}) == [
        "--pack", "/m/x.c3q", "--ctx", "4096",
    ]
    assert c3k.engine_args({"args": ["--pack", "/m/x.c3q"]}) == ["--pack", "/m/x.c3q"]
    assert c3k.engine_args({}) == []


def test_default_serve_flags():
    flags = c3k.default_serve_flags()
    assert flags["stop_token_ids"] == [2, 11]
    assert flags["bos_token_id"] == 1
    assert flags["pad_token_id"] == 0
    assert flags["enable_thinking"] is True
    assert flags["truncate_history_thinking"] is True
    assert flags["vision"] is False
    assert flags["drafter"] is False

    override = c3k.default_serve_flags({"enable_thinking": False, "truncate_history_thinking": False})
    assert override["enable_thinking"] is False
    assert override["truncate_history_thinking"] is False
