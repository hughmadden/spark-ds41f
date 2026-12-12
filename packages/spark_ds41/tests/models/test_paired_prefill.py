# SPDX-License-Identifier: Apache-2.0
"""Standalone paired-prefill checks. Only the packet layout test needs CPU PyTorch."""
from contextlib import nullcontext
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

_path = Path(__file__).resolve().parents[2] / "spark_ds41/tilelang/paired_prefill.py"
_spec = importlib.util.spec_from_file_location("test_kit.paired_prefill", _path)
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)


def plan(rank):
    instance = pp.PairedPrefill.__new__(pp.PairedPrefill)
    instance.rank = rank
    return instance


class PairedTests(unittest.TestCase):
    def test_gate(self):
        parallel = NS(tensor_parallel_size=8, pipeline_parallel_size=1)
        layer = NS(
            config=NS(parallel_config=parallel), is_draft=False,
            is_ced_decoder=False, layer_id=0, n_local_heads=8, n_local_groups=1,
            q_lora_rank=1280, o_lora_rank=1024, hidden_size=5120, head_dim=512,
            _sp_wo_rank_groups=lambda: (1,) * 8,
        )
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(pp.enabled(layer))
            os.environ["VLLM_DS41_TP8_PAIRED_PREFILL"] = "1"
            self.assertTrue(pp.enabled(layer))
            for name, value in [
                ("layer_id", 20), ("is_ced_decoder", True), ("is_draft", True),
                ("n_local_heads", 16), ("n_local_groups", 0), ("head_dim", 64),
                ("_sp_wo_rank_groups", lambda: (1,) * 7 + (0,)),
            ]:
                with patch.object(layer, name, value):
                    self.assertFalse(pp.enabled(layer))
            for field, size in [("tensor_parallel_size", 4), ("pipeline_parallel_size", 2)]:
                with patch.object(parallel, field, size):
                    self.assertFalse(pp.enabled(layer))

    def test_pure_prefill_only(self):
        sp = NS(world_size=8, rank=4, num_tokens=2049)
        swa = NS(is_decode=False, num_decode_tokens=0)
        p = plan(4)
        self.assertTrue(p.eligible(sp, swa, 2049))
        self.assertFalse(p.eligible(None, swa, 2049))
        self.assertFalse(p.eligible(sp, None, 2049))
        self.assertFalse(p.eligible(sp, swa, 2048))
        with patch.object(swa, "num_decode_tokens", 1):
            self.assertFalse(p.eligible(sp, swa, 2049))
        with patch.object(swa, "is_decode", True):
            self.assertFalse(p.eligible(sp, swa, 2049))
        with patch.object(sp, "num_tokens", 2047):
            self.assertFalse(p.eligible(sp, swa, 2047))

    def test_each_head_group_covers_whole_batch_once(self):
        for rows in range(1, 33216 + 1):
            local = (rows + 7) // 8
            for rank in range(4):
                lower, upper = pp.query_slice(rank, rows), pp.query_slice(rank + 4, rows)
                self.assertEqual((lower.start, lower.stop), (0, min(4 * local, rows)))
                self.assertEqual((upper.start, upper.stop), (lower.stop, rows))

    @unittest.skipIf(torch is None, "requires CPU PyTorch")
    def test_project_packs_values_and_scales_in_wo_b_shard_order(self):
        # Tiny batches exercise the actual pack and unpack with and without a
        # padded tail. Each (global row, head group) has a distinct byte pair.
        for rows in (23, 24):
            for rank in range(8):
                with self.subTest(rows=rows, rank=rank):
                    self._check_project(rows, rank)

    def _check_project(self, rows, rank):
        local = 3
        tags = torch.arange(1, 1 + 24 * 8, dtype=torch.uint8, device="cpu").view(24, 8)
        expected = torch.stack((tags, 255 - tags), dim=-1)
        expected[rows:] = 0
        columns = NS(zero_=lambda t: t.view(torch.uint8).zero_())
        runtime = NS(columns=columns, collectives=None)
        base, group = 4 * (rank // 4), rank % 4
        start = rank * local
        real = min(local, rows - start)
        sp = NS(local_rows=local, real_rows=real, unreduced=True)
        p = plan(rank)
        p.comm = p.wa = p.wa_sf = None
        half = expected[base * local : min(rows, (base + 4) * local)]

        def wo_a(o, _weight, _weight_sf, values, scales):
            pair = half[:, [group, group + 4]]
            for kind, t in enumerate((values, scales)):
                t.view(torch.uint8).view(len(o), 2, -1).copy_(pair[:, :, kind, None])

        def exchange(_comm, source, *pairs):
            self.assertEqual(source, rank)
            for kind, (send, recv) in enumerate(pairs):
                self.assertEqual(send.shape, (4, 2, local, (1024, 32)[kind]))
                for peer in range(4):
                    offset = (base + peer) * local
                    for slot in range(2):
                        sent = expected[offset : offset + local, group + 4 * slot, kind]
                        dest = send[peer, slot]
                        self.assertTrue(torch.equal(dest, sent[:, None].expand_as(dest)))
                        incoming = expected[start : start + local, peer + 4 * slot, kind]
                        recv[peer, slot].copy_(incoming[:, None])

        def wo_b(shard, xq, sf, out, n, padded):
            self.assertEqual((n, padded), (real, local))
            self.assertTrue(xq.is_contiguous() and sf.is_contiguous())
            self.assertEqual(xq.dtype, torch.float8_e4m3fn)
            self.assertEqual(sf.dtype, torch.uint8)
            live = expected[start : start + local, shard, 0]
            self.assertTrue(torch.equal(xq.view(torch.uint8)[:, 0], live))
            out[:, 0] = xq.view(torch.uint8)[:, 0]
            out[:, 1] = sf[:, 0]

        p.a_gemm = wo_a
        wo = NS(hidden=2, _project_sp_shard=wo_b)
        output = expected.new_empty((len(half), 16, 512), dtype=torch.bfloat16)
        with (
            patch.dict(sys.modules, {"test_kit": runtime}),
            patch.object(pp, "_exchange", exchange),
        ):
            parts = p.project(wo, output, sp)
        ref = expected[start : start + local].transpose(0, 1)
        self.assertTrue(torch.equal(parts, ref.to(torch.bfloat16)))

    def test_global_metadata_and_cache(self):
        layer = Mock()
        positions = range(30000, 32049)
        swa, lengths, topk = range(2049), range(2049), range(2049)
        for rank in (0, 7):
            span = slice(0, 1028) if rank == 0 else slice(1028, 2049)
            p = plan(rank)
            p.sinks, p.mla = object(), Mock()
            for indexed in (False, True):
                idx = dict(
                    indexed_indices=topk, indexed_lengths=lengths, indexed_page_table=topk
                ) if indexed else {}
                p.attend(layer, 2049, "Q", "O", positions, swa, lengths, **idx)
                args, kw = p.mla.run.call_args
                self.assertIs(args[1], layer.swa_cache_layer.kv_cache)
                self.assertEqual(args[2:6], (swa[span], lengths[span], p.sinks, positions[span]))
                self.assertEqual(kw["kernel"], "extend")
                if indexed:
                    self.assertIs(kw["idx_cache"], layer._owner().kv_cache)
                    for field in ("idx_indices", "idx_lengths", "idx_page_table"):
                        self.assertEqual(kw[field], topk[span])
                else:
                    self.assertEqual(set(kw), {"kernel"})

    def test_bitwise_check_consensus(self):
        p = plan(0)
        p.check_once, p.check, p.logger = True, True, Mock()
        layer, sp = Mock(layer_id=4), NS(num_tokens=2049)
        torch, dist = Mock(), Mock()
        torch.inference_mode.return_value = nullcontext()
        sync = Mock(return_value=nullcontext())
        modules = {
            "torch": torch,
            "vllm.distributed": dist,
            "vllm.utils.gpu_sync_debug": NS(gpu_sync_allowed=sync),
        }
        with patch.dict(sys.modules, modules):
            # Locally identical, one remote rank reported a mismatch.
            torch.equal.return_value = True
            torch.tensor.return_value.item.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "layer 4 differs"):
                p.verify(layer, Mock(), "reference", sp)
            self.assertTrue(p.check)
            torch.tensor.return_value.item.return_value = 0
            p.verify(layer, Mock(), "reference", sp)
            self.assertFalse(p.check)
            self.assertEqual(torch.distributed.all_reduce.call_count, 2)
            self.assertEqual(sync.call_count, 2)
            layer._wo_projection_weights.project_sp.assert_called_with("reference", sp)

    def test_exchange_absolute_peers_and_group_order(self):
        # Simulate the grouped TP sends, matching each directed pair FIFO.
        class Packet:
            def __init__(self, value=None):
                self.value = value

            def copy_(self, source):
                self.value = source.value

        sends, recvs, results = {}, {}, {}
        for rank in range(8):
            comm = Mock()
            comm.send.side_effect = lambda t, dst: sends.setdefault((rank, dst), []).append(t)
            comm.recv.side_effect = lambda t, src: recvs.setdefault((src, rank), []).append(t)
            base = rank // 4 * 4
            pairs = []
            for kind in ("x", "sf"):
                send = [
                    Packet([(kind, base + d, rank % 4 + g) for g in (0, 4)])
                    for d in range(4)
                ]
                recv = [Packet() for _ in range(4)]
                results[rank, kind] = recv
                pairs.append((send, recv))
            pp._exchange(comm, rank, *pairs)
            comm.group_start.assert_called_once_with()
            comm.group_end.assert_called_once_with()
        self.assertEqual(len(sends), 8 * 3)
        self.assertEqual(set(sends), set(recvs))
        for (src, dst), packets in sends.items():
            self.assertEqual(src // 4, dst // 4)
            self.assertNotEqual(src, dst)
            self.assertEqual(len(packets), 2)
            for out, incoming in zip(packets, recvs[src, dst], strict=True):
                incoming.copy_(out)
        for (dst, kind), recv in results.items():
            for group in range(8):
                self.assertEqual(recv[group % 4].value[group // 4], (kind, dst, group))


if __name__ == "__main__":
    unittest.main()
