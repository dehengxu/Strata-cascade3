"""The Nemotron-Labs-Cascade-3-30B-A3B family: its pack pin, engine component, tokens and sources.

Pure data and small helpers; memory sizing and engine flags live in ``cascade3_fit.py``.
Cascade-3 runs as a sibling engine binary (``strata-cascade3``, architecture ``nemotron_h_moe``).
It has no drafter, no vision encoder, and uses a greedy CUDA decode path today.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

FAMILY = "cascade-3"
TAG = "cascade3-"
MODEL_NAME = "Nemotron-Labs-Cascade-3-30B-A3B"
ARCH = "nemotron_h_moe"
SHAPE = "cascade3"
COMPONENT = "strata-cascade3"
EXE = "strata-cascade3.exe" if os.name == "nt" else "strata-cascade3"
TITLE = "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B"
BY = "Native Q4G32 Strata pack of NVIDIA's OpenMDW-1.1 model"

HF_REPO = "kingdonb/Nemotron-Labs-Cascade-3-30B-A3B-Q4G32-Strata"
ORIGINAL_REPO = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
REPO = ORIGINAL_REPO
LICENSE_NOTE = "OpenMDW-1.1 (nvidia/Nemotron-Labs-Cascade-3-30B-A3B)"

BUILDS = ("Q4G32",)
DEFAULT_BUILD = "Q4G32"
PACK_FILE = "cascade3-q4g32-bf16trunk.c3q"
MODEL_FILES = {"Q4G32": PACK_FILE}

#: file name -> (bytes, sha256)
FILES = {
    PACK_FILE: (20_948_321_024, "7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09"),
}

TOKENIZER_NEEDED = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)

BUILD_ABOUT = {
    "Q4G32": (
        "native Q4G32 routed experts with a BF16/FP32 trunk (19.51 GiB .c3q pack); "
        "runs at 32.85 tok/s @ 131K context on an RTX 5060 Ti 16 GB (1,875 / 2,944 VRAM expert slots)"
    ),
}

# ---- model constants ----
BLOCKS = 52
EXPERTS = 2944
VOCAB = 131_072
DEFAULT_CONTEXT = 131_072
MAX_CONTEXT = 131_072
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)
KV_BYTES_PER_TOKEN = 6144       # BF16 KV planes per token per slot
MAMBA_STATE_MIB_PER_SLOT = 48.0 # FP32 Mamba-2 state per slot
TRUNK_GIB = 4.10
EXPERT_MIB_Q4G32 = 5.35
VRAM_RESERVE_MIB = 512.0
PARALLEL_CHOICES = (1,)
DEFAULT_PARALLEL = 1

# ---- tokens ----
BOS_ID = 1
EOS_IDS = (2, 11)
PAD_ID = 0
END_TEXTS = ("</s>",)

SOURCES_FILE = Path(__file__).resolve().parents[1] / "data" / "cascade3-sources.json"


def load_sources() -> dict:
    """Return parsed ``terminal/data/cascade3-sources.json`` (or a closed default)."""
    try:
        data = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {"released": False, "sources": []}


def is_released() -> bool:
    """True only when ``cascade3-sources.json`` sets ``released: true`` or env overrides it."""
    if os.environ.get("STRATA_CASCADE3_SHOW") == "1":
        return True
    return bool(load_sources().get("released"))


def is_cascade3_path(path: str | Path | None) -> bool:
    """True when *path* points at a Cascade-3 ``.c3q`` pack."""
    if not path:
        return False
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    return name.endswith(".c3q") and "cascade3" in name
