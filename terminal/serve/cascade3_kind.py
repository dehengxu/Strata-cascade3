"""Nemotron-Labs-Cascade-3-30B-A3B engine metadata as serve sees it.

Cascade-3 runs as a sibling engine binary (``strata-cascade3``,
architecture ``nemotron_h_moe``).  It has no drafter, no vision encoder,
and does not use Mistral's Tekken tokenizer.
"""
from __future__ import annotations

ARCH = "nemotron_h_moe"
ARCH_ALIASES = ("nemotron_h_moe", "nemotron_h")
EXE_PREFIX = "strata-cascade3"
REFERENCE = "component:strata-cascade3"

BOS_TOKEN_ID = 1
EOS_TOKEN_IDS = (2, 11)
PAD_TOKEN_ID = 0
END_TEXTS = ("</s>",)

MODEL_IDS = (
    "cascade-3",
    "cascade3",
    "nemotron-labs-cascade-3-30b-a3b",
    "nemotron-h-moe",
)

ENABLE_THINKING_DEFAULT = True
TRUNCATE_HISTORY_THINKING_DEFAULT = True
HAS_VISION = False
HAS_DRAFTER = False


def _base(exe) -> str:
    """File name of *exe* regardless of path separator."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_cascade3(cfg: dict | None) -> bool:
    """True when *cfg* describes a Cascade-3 run config."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in ARCH_ALIASES:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_cascade3_exe(exe) -> bool:
    """True when *exe* names the Cascade-3 engine binary."""
    return _base(exe).startswith(EXE_PREFIX)


def default_serve_flags(cfg: dict | None = None) -> dict:
    """Default serve behavior flags for Cascade-3 (no drafter, no vision)."""
    opts = cfg if isinstance(cfg, dict) else {}
    return {
        "stop_token_ids": list(EOS_TOKEN_IDS),
        "bos_token_id": BOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "enable_thinking": bool(opts.get("enable_thinking", ENABLE_THINKING_DEFAULT)),
        "truncate_history_thinking": bool(
            opts.get("truncate_history_thinking", TRUNCATE_HISTORY_THINKING_DEFAULT)
        ),
        "vision": False,
        "drafter": False,
    }


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Return the engine CLI arguments for a Cascade-3 run config.

    ``--serve`` is put first by the caller (server.py's StrataEngine spawn), so it is stripped
    here the way nemochonk_kind does - a config that stores it (setup writes --serve via
    cascade3_fit.engine_args) must not spawn a doubled flag.
    """
    del exe, announce
    return [str(a) for a in cfg.get("args") or [] if str(a) != "--serve"]


def sampling_keys(sampling: dict | None = None) -> str:
    """Format GEN sampling keys supported by ``strata-cascade3`` (temperature, top_p, top_k, seed)."""
    if not isinstance(sampling, dict):
        return ""
    keys = ""
    t = sampling.get("temperature")
    if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0:
        keys += f" temperature={float(t):g}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and not isinstance(tp, bool) and 0.0 < float(tp) < 1.0:
            keys += f" top_p={float(tp):g}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk > 0:
            keys += f" top_k={tk}"
    seed = sampling.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
        keys += f" seed={seed}"
    return keys
