# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU checks for the experimental TP8 expert-panel schedule."""
import ast
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, patch

_root = Path(__file__).resolve().parents[2] / "spark_ds41/tilelang"
_spec = importlib.util.spec_from_file_location("test_kit.moe_panels", _root / "moe_panels.py")
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


def plan():
    return NS(
        hidden=5120, topk=6, num_experts=384, intermediate=320, block_N=128,
        slot_map=False, narrow_codes=True, max_rows=32768,
    )


def layout():
    return NS(
        world_size=8, rank=7, local_rows=1025, num_tokens=8193, padded_rows=8200,
        unreduced=True,
    )


class PanelTests(unittest.TestCase):
    def test_gate(self):
        p = plan()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(mp.panel_count(p), 0)
            for n in (2, 4):
                os.environ["VLLM_DS41_TP8_MOE_PANELS"] = str(n)
                for k in (128, 256, 320):
                    p.intermediate = k
                    self.assertEqual(mp.panel_count(p), n)
                for name, value in (
                    ("slot_map", True), ("narrow_codes", False), ("max_rows", 4096),
                    ("hidden", 4096), ("num_experts", 128), ("topk", 8),
                ):
                    with patch.object(p, name, value):
                        self.assertEqual(mp.panel_count(p), 0)
            os.environ["VLLM_DS41_TP8_MOE_PANELS"] = "3"
            with self.assertRaises(ValueError):
                mp.panel_count(p)

    def test_sp_only(self):
        sp = layout()
        self.assertFalse(mp.eligible(None, 8193))
        self.assertTrue(mp.eligible(sp, 8193))
        self.assertFalse(mp.eligible(sp, 8200))
        for k, v in (("world_size", 4), ("unreduced", False)):
            with patch.object(sp, k, v):
                self.assertFalse(mp.eligible(sp, 8193))
        for n in (1, 192, 8191, 65536):
            sp.num_tokens = n
            self.assertFalse(mp.eligible(sp, n))

    def test_kernel_offsets(self):
        # Execute the actual combine body as scalar Python, one CTA at a time.
        # Use small integer values exactly representable by FP32. This tests
        # indexing, missing routes and addition order, not TileLang codegen.
        module = ast.parse((_root / "moe.py").read_text())
        fn = next(f for f in module.body if getattr(f, "name", "") == "moe_panel_combine")
        fn.decorator_list = []
        t = NS(
            prim_func=lambda f: f, Tensor=lambda *a: None,
            dynamic=lambda _: (2, 6), bfloat16=float, int32=int, float32=float,
            alloc_fragment=lambda shape, ty: [ty()] * shape[0],
            alloc_local=lambda shape, ty: [ty()] * shape[0], cast=lambda x, ty: ty(x),
            Parallel=range, unroll=range, clear=lambda x: None,
        )
        scope = {"T": t, "pdl": NS(chain=lambda: None)}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "moe.py", "exec"), scope)
        hidden = 5120
        pos = ((3, -1, 1, 4, -1, 2), (2, 0, 5, 1, 4, 3))
        routes = {(r, k): v for r in range(2) for k, v in enumerate(pos[r])}
        y = {(r, d): 100 * r + d for r in range(6) for d in range(hidden)}
        shared = {(r, d): d - r for r in range(2) for d in range(hidden)}
        for n in (2, 4):
            width = hidden // n
            block = 256 if n == 4 else 512
            for i in range(n):
                combine = scope["moe_panel_combine"](hidden, 6, n, i)
                out = {}
                for r in range(2):
                    for bd in range(width // block):
                        t.Kernel = lambda *a, **kw: nullcontext((bd, r))
                        combine(y, routes, shared, out)
                    for j in range(width):
                        d = i * width + j
                        ref = sum(y[v, d] for v in pos[r] if v >= 0) + shared[r, d]
                        self.assertEqual(out[r, j], ref)
                self.assertEqual(len(out), 2 * width)

    @patch.dict(os.environ, VLLM_DS41_TP8_MOE_PANELS_CHECK="0")
    def test_exchange_order(self):
        for n in (2, 4):
            p, sp = plan(), layout()
            events = []
            def record(name):
                return lambda *a: events.append(name)

            p.panel_down = {i: record(("down", i)) for i in range(n)}
            p.panel_combine = {i: record(("combine", i)) for i in range(n)}
            torch = MagicMock()
            main, side = Mock(), Mock()
            main.wait_stream = record("join")
            side.wait_stream = record("ready")
            torch.cuda.current_stream.return_value = main
            torch.cuda.stream.return_value = nullcontext()
            sp.exchange_into = record("exchange")
            cols = NS(zero_=record("zero"))
            runtime = NS(_side_stream=lambda device: side)
            modules = {
                "torch": torch, "test_kit": NS(columns=cols),
                "spark_ds41.model": NS(sp_prefill=runtime), "vllm.logger": Mock(),
            }
            shared = MagicMock(dtype=torch.bfloat16)
            pipe = mp.PanelExchange(p, sp)
            pipe.first_down("x", "y")
            pipe.bind(Mock(), {"route_pos": "routes"}, shared)
            with patch.dict(sys.modules, modules):
                parts = pipe.exchange_panels(sp, (5120,), torch.bfloat16, "cuda", record("then"))
                expected = []
                for i in range(n):
                    expected.extend([("down", i), ("combine", i), "zero", "ready", "exchange"])
                self.assertEqual(events, expected + ["then", "join"])
                self.assertEqual(torch.empty.call_args.args[0], (n, 8, 1025, 5120 // n))
                self.assertIs(parts, torch.cat.call_args.kwargs["out"])
                self.assertEqual(torch.cat.call_args.kwargs["dim"], -1)
                self.assertEqual(torch.empty_like.return_value.__getitem__.return_value.copy_.call_count, n)
                sp.exchange_into = Mock(side_effect=ValueError("exchange failure"))
                with self.assertRaisesRegex(ValueError, "exchange failure"):
                    pipe.exchange_panels(sp, (5120,), torch.bfloat16, "cuda", None)
                self.assertEqual(events[-1], "join")

    @patch.dict(os.environ, VLLM_DS41_TP8_MOE_PANELS_CHECK="first")
    def test_check_consensus(self):
        p, sp = plan(), layout()
        p.panel_down, p.prefill_down = [Mock(), Mock()], Mock()
        sp.project_reduce_scatter = Mock()
        pipe = mp.PanelExchange(p, sp)
        pipe.first_down("x", "y")
        pipe.bind(Mock(), {"route_pos": "routes"}, Mock())
        torch = Mock()
        torch.inference_mode.return_value = nullcontext()
        torch.equal.return_value = True
        modules = {
            "torch": torch, "spark_ds41.model": Mock(), "vllm.distributed": Mock(),
            "vllm.utils.gpu_sync_debug": NS(gpu_sync_allowed=nullcontext),
        }
        with patch.dict(sys.modules, modules):
            torch.tensor.return_value.item.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "differ on 1 ranks"):
                pipe.verify(Mock(), "cuda", Mock())
            self.assertTrue(mp.PanelExchange(p, sp).check)
            torch.tensor.return_value.item.return_value = 0
            pipe.verify(Mock(), "cuda", Mock())
            self.assertFalse(mp.PanelExchange(p, sp).check)
            self.assertEqual(torch.distributed.all_reduce.call_count, 2)
            p.prefill_down.assert_called_with("x", "y")


if __name__ == "__main__":
    unittest.main()
