"""Unit tests for Cascade-3 Control scaffolding (cascade3_family / cascade3_fit)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL_ROOT = Path(__file__).resolve().parents[2]
if str(TERMINAL_ROOT) not in sys.path:
    sys.path.insert(0, str(TERMINAL_ROOT))

from strata_control import cascade3_family as F  # noqa: E402
from strata_control import cascade3_fit as FIT  # noqa: E402


class TestCascade3Control(unittest.TestCase):
    def test_pack_pin_and_sources(self):
        size, sha = F.FILES[F.PACK_FILE]
        self.assertEqual(size, 20_948_321_024)
        self.assertEqual(len(sha), 64)
        self.assertEqual(sha, "7078e81d36ad1aa97a2ae45118bafc42b06de1417c5dbf21fd0acae4960d6b09")
        data = json.loads(F.SOURCES_FILE.read_text(encoding="utf-8"))
        self.assertTrue(data["released"])
        self.assertIn(F.HF_REPO, data["sources"][0]["base"])

    def test_path_detection(self):
        self.assertTrue(F.is_cascade3_path("/models/cascade3-q4g32-bf16trunk.c3q"))
        self.assertFalse(F.is_cascade3_path("/models/NemoChonk-Nano-95B-A7B-Ultra.strata"))
        self.assertFalse(F.is_cascade3_path(None))

    def test_plan_matches_rtx_5060_ti_16gb(self):
        plan = FIT.plan_cascade3(vram_gib=15.48, ram_gib=64.0, ctx=131_072, slots=1)
        self.assertTrue(plan["fits"])
        self.assertEqual(plan["vram_expert_total"], 2944)
        # Expect ~1,800-2,000 VRAM expert slots on 16 GB at 131K (measured: 1,875)
        self.assertGreaterEqual(plan["vram_expert_slots"], 1700)
        self.assertLessEqual(plan["vram_expert_slots"], 2100)
        self.assertAlmostEqual(plan["pinned_ram_gib"], 15.38, places=1)

    def test_engine_args(self):
        args = FIT.engine_args("/m/cascade3-q4g32-bf16trunk.c3q", ctx=65536, slots=1, vram_experts_mb=10000)
        self.assertEqual(
            args,
            [
                "--serve", "--pack", "/m/cascade3-q4g32-bf16trunk.c3q",
                "--backend", "cuda", "--ctx", "65536", "--slots", "1",
                "--vram-experts-mb", "10000",
            ],
        )

    def test_shape_engine_and_serve_kind(self):
        from strata_control import shape_engine
        from serve import cascade3_kind
        self.assertIn("cascade3", shape_engine.CUSTOM_SHAPES)
        self.assertEqual(shape_engine.component_id("cascade3"), "strata-cascade3")
        self.assertTrue(shape_engine.exe_name("cascade3").startswith("strata-cascade3"))
        self.assertEqual(
            cascade3_kind.engine_args({"args": ["--pack", "/m/x.c3q", "--ctx", "4096"]}),
            ["--pack", "/m/x.c3q", "--ctx", "4096"],          # no --serve: the caller (StrataEngine) puts it first
        )
        self.assertEqual(
            cascade3_kind.engine_args({"args": ["--serve", "--pack", "/m/x.c3q"]}),
            ["--pack", "/m/x.c3q"],                            # a config that stores it: not doubled on the command line
        )
        self.assertEqual(cascade3_kind.sampling_keys({"temperature": 0.0}), "")
        self.assertEqual(
            cascade3_kind.sampling_keys({"temperature": 0.6, "top_p": 0.95, "top_k": 40, "seed": 7}),
            " temperature=0.6 top_p=0.95 top_k=40 seed=7",
        )


if __name__ == "__main__":
    unittest.main()
