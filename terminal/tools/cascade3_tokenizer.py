"""Build Strata's serve tokenizer directory for Nemotron-Labs-Cascade-3-30B-A3B.

Converts the Hugging Face ``tokenizer.json`` (byte-level BPE, 131,072 vocab) and
``chat_template.jinja`` into Strata's ``vocab.json``, ``merges.txt``,
``token_type.json``, ``tokenizer.json`` (serve metadata), and
``chat_template.jinja``.
"""
from __future__ import annotations

import json
from pathlib import Path

PRE = "nemochonk"
DEFAULT_BOS = 1
DEFAULT_EOS = 11
DEFAULT_PAD = 0


def convert(
    tokenizer_json,
    chat_template: str,
    out_dir,
    *,
    bos: int = DEFAULT_BOS,
    eos: int = DEFAULT_EOS,
    pad: int = DEFAULT_PAD,
) -> dict:
    """Write Strata's serve tokenizer directory from HF tokenizer.json + chat_template."""
    tok = json.loads(tokenizer_json) if isinstance(tokenizer_json, (str, bytes)) else tokenizer_json
    base = tok["model"]["vocab"]
    added = tok.get("added_tokens") or []
    size = max(max(base.values()) if base else -1, max((int(a["id"]) for a in added), default=-1)) + 1
    tokens: list[str | None] = [None] * size
    types = [1] * size
    for t, i in base.items():
        tokens[int(i)] = t
    for a in added:
        aid = int(a["id"])
        tokens[aid] = a["content"]
        types[aid] = 3 if a.get("special") else 4
    for i, t in enumerate(tokens):
        if t is None:
            tokens[i] = f"<|unused_{i}|>"
            types[i] = 1
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"].get("merges", [])]
    special = {"bos": int(bos), "eos": int(eos), "pad": int(pad)}
    cfg = {
        "model": "gpt2",
        "pre": PRE,
        "vocab_size": size,
        "n_merges": len(merges),
        "special_ids": special,
        "add_bos_token": True,
        "source": "Nemotron-Labs-Cascade-3-30B-A3B tokenizer.json + chat_template.jinja",
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(
        json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8"
    )
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "chat_template.jinja").write_text(chat_template, encoding="utf-8", newline="\n")
    return cfg


def convert_files(
    hf_json_path,
    template_path,
    out_dir,
    *,
    bos: int = DEFAULT_BOS,
    eos: int = DEFAULT_EOS,
    pad: int = DEFAULT_PAD,
) -> dict:
    return convert(
        Path(hf_json_path).read_text(encoding="utf-8"),
        Path(template_path).read_text(encoding="utf-8"),
        out_dir,
        bos=bos,
        eos=eos,
        pad=pad,
    )
