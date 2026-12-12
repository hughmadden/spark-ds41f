"""Check the real plan and scratch on CPU. Only the GPU test executes TileLang."""

import importlib.util
import math
import os
import random
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import torch
except ImportError:
    torch = None


def load_plan():
    path = Path(__file__).resolve().parents[1] / "packages/spark_ds41/spark_ds41/tilelang/moe.py"
    spec = importlib.util.spec_from_file_location("spark_ds41.tilelang.moe", path)
    module = importlib.util.module_from_spec(spec)
    tl, pkg, gemm = MagicMock(), MagicMock(), MagicMock()
    tl.cdiv = lambda a, b: -(-a // b)
    gemm.scale_words = lambda k: -(-k // 128)
    pkg.prepare.call.side_effect = lambda fn, *args, **kw: (fn, args, kw)
    with patch.dict(
        sys.modules,
        {
            spec.name: module,
            "tilelang": tl,
            "tilelang.language": tl.language,
            "tilelang.language.builtin": MagicMock(),
            "spark_ds41.tilelang": pkg,
            "spark_ds41.tilelang.gemm": gemm,
            "spark_ds41.tilelang.linear": MagicMock(),
            "spark_ds41.tilelang.scale_codes": MagicMock(),
        },
    ):
        spec.loader.exec_module(module)
    return module


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class CompactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The stub package only implements the decode dependencies.
        env = patch.dict(os.environ)
        env.start()
        cls.addClassCleanup(env.stop)
        os.environ.pop("VLLM_DS41_TP8_MOE_PANELS", None)
        cls.m = load_plan()

    def test_guards(self):
        plan = self.m.MoeExpertsV41Plan
        for args, options in [
            ((384, 6, 5120, 320), {}),
            ((384, 6, 5120, 320), {"compact_tp": 4}),
            ((128, 3, 5120, 320), {"compact_tp": 8}),
            ((384, 6, 5120, 576), {"compact_tp": 8}),
            ((384, 6, 5120, 320), {"compact_tp": 8, "num_slots": 128}),
            ((384, 6, 5120, 320), {"compact_tp": 8, "narrow_codes": False}),
        ]:
            p = plan(*args, **options)
            self.assertFalse(p.compact_dispatch)
            self.assertNotIn("compact_down", p.kernels())

    def test_plan_and_workspace(self):
        for width in (128, 320):
            p = self.m.MoeExpertsV41Plan(384, 6, 5120, width, compact_tp=8)
            for name in p.kernels():
                setattr(p, name, name)
            for dtype in (torch.int32, torch.int64):
                for rows in (*range(1, 195), 1024, 32768):
                    d = p._dispatch_for(rows, dtype)
                    compact = rows <= 192
                    self.assertEqual(d.compact_output, compact)
                    self.assertEqual(p._kernels_for(rows)[-1].startswith("compact"), compact)
                    specs = p.workspace_specs(rows, dtype)
                    shape = specs[-1][0]
                    slots = rows * 6 if compact else d.tiles(rows) * d.block_M
                    need_h = 0 if p._is_fused_rows(rows) else d.tiles(rows) * d.block_M * 2 * width
                    self.assertGreaterEqual(math.prod(shape), max(need_h, slots * 5120))
                    if not compact:
                        continue
                    if p._is_fused_rows(rows):
                        self.assertEqual(shape, (rows * 6, 5120))
                    if rows in (1, 6, 16, 17, 85, 86, 192):
                        called = []
                        for name in ("tiny", "fused", "count", "layout", "scatter"):
                            setattr(d, name, lambda *xs, name=name: called.append(name))
                        d.dispatch(
                            torch.empty(rows, 6, dtype=dtype),
                            None,
                            [None] * len(d.workspace_specs(rows)),
                        )
                        expected = (
                            ["tiny"]
                            if rows <= 16
                            else (["fused"] if rows <= 85 else ["count", "layout", "scatter"])
                        )
                        self.assertEqual(called, expected)
                        for part in ("tiny", "fused", "scatter"):
                            self.assertTrue(d.kernels()[part][2]["compact_output"])

    def test_ordered_sum(self):
        # Simulate stores with unique, repeated and masked destinations, then
        # compare the integer bits after the same FP32 additions and BF16 cast.
        rng = random.Random(123)
        generator = torch.Generator().manual_seed(123)
        for rows in (1, 6, 16, 17, 72, 86, 192):
            ids = [rng.choice([-1, 0, 1, rng.randrange(384)]) for _ in range(rows * 6)]
            order, positions = [], [-1] * len(ids)
            for expert in sorted(set(ids) - {-1}):
                for i, e in enumerate(ids):
                    if e == expert:
                        positions[i] = len(order)
                        order.append(i)
                order.extend([-1] * (-len(order) % 16))
            original = torch.randn(len(order), 8, generator=generator).bfloat16()
            dense = torch.full((len(ids), 8), float("nan")).bfloat16()
            for j, route in enumerate(order):
                if route >= 0:
                    dense[route] = original[j]

            def combine(buf, pos):
                acc = torch.zeros(rows, 8)
                for i, j in enumerate(pos):
                    if j >= 0:
                        acc[i // 6] += buf[j].float()
                return acc.bfloat16().view(torch.int16)

            direct = [i if e >= 0 else -1 for i, e in enumerate(ids)]
            self.assertTrue(torch.equal(combine(original, positions), combine(dense, direct)))


if __name__ == "__main__":
    unittest.main()
