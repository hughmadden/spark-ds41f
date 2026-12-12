"""CPU-only dispatch and layout checks. No GPU or network kernels execute here."""

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import torch
except ImportError:
    torch = None


@patch.dict(os.environ, SPARK_DS41F_TP8_PACKED_RS_AG="1")
def load_collectives():
    path = (
        Path(__file__).resolve().parents[1]
        / "packages/spark_ds41/spark_ds41/tilelang/collectives.py"
    )
    spec = importlib.util.spec_from_file_location("_tp8_collectives", path)
    mod = importlib.util.module_from_spec(spec)
    tilelang = MagicMock()
    with patch.dict(
        sys.modules,
        {
            spec.name: mod,
            "tilelang": tilelang,
            "tilelang.language": tilelang.language,
            "vllm.distributed.device_communicators.pynccl": MagicMock(),
            "spark_ds41.tilelang": MagicMock(),
        },
    ):
        spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class PackedCollectiveTests(unittest.TestCase):
    def setUp(self):
        self.c = load_collectives()

    def test_eligibility(self):
        use = self.c._use_tp8_packed_rs_ag
        x = torch.empty(193, 5120, dtype=torch.bfloat16)
        self.assertFalse(use(x[:35], 8))
        with patch.object(torch.Tensor, "is_cuda", True):
            for rows in range(1, 194):
                self.assertEqual(use(x[:rows], 8), 16 <= rows <= 192)
            for t in (x[:35, :4096].contiguous(), x[:35].float(), x[:35:2], x[:35, None]):
                self.assertFalse(use(t, 8))
            self.assertFalse(use(x[:35], 4))
            self.c._TP8_PACKED_RS_AG = False
            self.assertFalse(use(x[:35], 8))

    def test_both_legs_checked_before_send(self):
        x = torch.empty(35, 5120, dtype=torch.bfloat16)
        with patch.object(torch.Tensor, "is_cuda", True):
            for rs, ag in ((False, True), (True, False)):
                comm = MagicMock(world_size=8, disabled=False)
                comm.should_reduce_scatter.return_value = rs
                comm.should_all_gather.return_value = ag
                with self.assertRaisesRegex(RuntimeError, "SparkNet"):
                    self.c.all_reduce_rank_order(None, x, 0, 8, roce_comm=comm)
                comm.reduce_scatter.assert_not_called()
                comm.all_gather.assert_not_called()

    def test_rank_chunks(self):
        # Emulate a fixed-order reduction with a different marker per element.
        gen = torch.Generator().manual_seed(1)
        with patch.object(torch.Tensor, "is_cuda", True):
            for rows in (16, 25, 33, 35, 36, 37, 191, 192):
                xs = torch.randn(8, rows, 5120, generator=gen).bfloat16()
                total = xs[0].float()
                for part in xs[1:]:
                    total.add_(part)
                expected = total.bfloat16()
                shards = expected.flatten().chunk(8)
                for rank, x in enumerate(xs):
                    comm = MagicMock(world_size=8, disabled=False)
                    comm.reduce_scatter.return_value = shards[rank].view(rows, 640)
                    comm.all_gather.return_value = torch.cat(shards).view(-1, 640)
                    got = self.c.all_reduce_rank_order(None, x, rank, 8, roce_comm=comm)
                    packed, dim = comm.reduce_scatter.call_args.args
                    self.assertEqual(dim, 0)
                    self.assertEqual(packed.shape, (rows * 8, 640))
                    self.assertEqual(packed.data_ptr(), x.data_ptr())
                    self.assertTrue(
                        torch.equal(packed.chunk(8)[rank].flatten(), x.flatten().chunk(8)[rank])
                    )
                    comm.all_gather.assert_called_once_with(comm.reduce_scatter.return_value, 0)
                    self.assertTrue(torch.equal(got, expected))


if __name__ == "__main__":
    unittest.main()
