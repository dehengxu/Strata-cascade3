"""Memory planning and CLI flag construction for ``strata-cascade3``."""
from __future__ import annotations

from strata_control import cascade3_family as F

#: Flags that ``engine/src/cascade3/c3_main.cpp`` actually parses.
ENGINE_FLAGS = {
    "serve": "--serve",
    "pack": "--pack",
    "model_dir": "--model-dir",
    "backend": "--backend",
    "ctx": "--ctx",
    "slots": "--slots",
    "vram_experts_mb": "--vram-experts-mb",
    "cpu_fallback": "--cpu-fallback",
}

MIN_VRAM_GIB = 8.0
MIN_RAM_GIB = 24.0
PINNED_EXPERTS_GIB = (F.EXPERTS * F.EXPERT_MIB_Q4G32) / 1024.0  # ~15.38 GiB


def plan_cascade3(
    vram_gib: float,
    ram_gib: float,
    ctx: int = F.DEFAULT_CONTEXT,
    slots: int = F.DEFAULT_PARALLEL,
) -> dict:
    """Estimate VRAM expert slots and host-RAM need for a Q4G32 ``.c3q`` serve."""
    eff_ctx = max(1, min(int(ctx), F.MAX_CONTEXT))
    eff_slots = max(1, int(slots))
    kv_gib = (eff_ctx * eff_slots * F.KV_BYTES_PER_TOKEN) / (2 ** 30)
    mamba_gib = (eff_slots * F.MAMBA_STATE_MIB_PER_SLOT) / 1024.0
    reserve_gib = F.VRAM_RESERVE_MIB / 1024.0
    free_for_experts_gib = max(0.0, float(vram_gib) - F.TRUNK_GIB - kv_gib - mamba_gib - reserve_gib)
    vram_slots = min(F.EXPERTS, int((free_for_experts_gib * 1024.0) / F.EXPERT_MIB_Q4G32))
    hit_frac = vram_slots / float(F.EXPERTS)
    fits = float(vram_gib) >= MIN_VRAM_GIB and float(ram_gib) >= MIN_RAM_GIB and vram_slots > 0
    return {
        "family": F.FAMILY,
        "build": F.DEFAULT_BUILD,
        "ctx": eff_ctx,
        "slots": eff_slots,
        "trunk_gib": round(F.TRUNK_GIB, 2),
        "kv_gib": round(kv_gib, 2),
        "mamba_gib": round(mamba_gib, 2),
        "reserve_gib": round(reserve_gib, 2),
        "pinned_ram_gib": round(PINNED_EXPERTS_GIB, 2),
        "vram_expert_slots": vram_slots,
        "vram_expert_total": F.EXPERTS,
        "vram_expert_fraction": round(hit_frac, 4),
        "fits": fits,
    }


def engine_args(
    pack_path: str,
    *,
    backend: str = "cuda",
    ctx: int = F.DEFAULT_CONTEXT,
    slots: int = F.DEFAULT_PARALLEL,
    vram_experts_mb: int | None = None,
    cpu_fallback: bool = False,
) -> list[str]:
    """Build the ``strata-cascade3`` command-line arguments for ``--serve``."""
    args = [
        ENGINE_FLAGS["serve"],
        ENGINE_FLAGS["pack"], str(pack_path),
        ENGINE_FLAGS["backend"], str(backend),
        ENGINE_FLAGS["ctx"], str(max(1, min(int(ctx), F.MAX_CONTEXT))),
        ENGINE_FLAGS["slots"], str(max(1, int(slots))),
    ]
    if vram_experts_mb is not None:
        args.extend([ENGINE_FLAGS["vram_experts_mb"], str(int(vram_experts_mb))])
    if cpu_fallback:
        args.append(ENGINE_FLAGS["cpu_fallback"])
    return args
