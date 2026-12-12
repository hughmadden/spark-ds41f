# SPDX-License-Identifier: Apache-2.0
"""Optional TP8 prefill schedule for the 1017 encoder.

A sparse MLA CTA covers at least 16 heads. Give each rank two 8-head
groups, and half the query rows. Keep the original 8-way KV writers,
indexing, and output accumulation. Query rows stay in global token order.

Set VLLM_DS41_TP8_PAIRED_PREFILL=1 on all eight workers. Optionally set
VLLM_DS41_TP8_PAIRED_PREFILL_CHECK=first to verify each layer once, or
=1 to verify every qualifying forward. Exclude checked steps from timing.
"""
import os

_MIN_ROWS = 2048


def enabled(layer):
    if os.getenv("VLLM_DS41_TP8_PAIRED_PREFILL") != "1":
        return False
    parallel = layer.config.parallel_config
    return (
        parallel.tensor_parallel_size == 8 and parallel.pipeline_parallel_size == 1
        and not layer.is_draft and not layer.is_ced_decoder and layer.layer_id < 20
        # Reject padded attention shapes uniformly before rank-local checks.
        and layer._sp_wo_rank_groups() == (1,) * 8
        and layer.n_local_heads == 8 and layer.n_local_groups == 1
        and layer.q_lora_rank == 1280 and layer.o_lora_rank == 1024
        and layer.hidden_size == 5120 and layer.head_dim == 512
    )


def query_slice(rank, rows):
    """The contiguous union of this rank's four SP destination shards."""
    stride = 4 * ((rows + 7) // 8)
    start = min(rows, (rank // 4) * stride)
    return slice(start, min(rows, start + stride))


def _exchange(comm, rank, *pairs):
    """Two independent four-peer exchanges on the existing TP communicator.

    Packets are [destination, group in pair, local row, column]. Peer indices
    in the communicator are absolute TP ranks, including on the upper half.
    """
    base = 4 * (rank // 4)
    here = rank % 4
    for send, recv in pairs:
        recv[here].copy_(send[here])
    comm.group_start()
    try:
        for send, recv in pairs:
            for peer in range(4):
                if peer != here:
                    comm.send(send[peer], base + peer)
                    comm.recv(recv[peer], base + peer)
    finally:
        comm.group_end()


class PairedPrefill:
    def __init__(self, layer):
        from vllm.logger import init_logger

        from . import prepare
        from .gemm import fp8w_bf16_gemm_cast
        from .linear import _block32_kernels
        from .rope import rope_call
        from .wo import _WO_A_COMMON, _WO_A_SHARDS, _wo_a_tile

        self.logger = init_logger(__name__)
        mode = os.getenv("VLLM_DS41_TP8_PAIRED_PREFILL_CHECK", "0")
        if mode not in ("0", "1", "first"):
            raise ValueError("VLLM_DS41_TP8_PAIRED_PREFILL_CHECK must be 0, 1 or first")
        self.check = mode != "0"
        self.check_once = mode == "first"
        self.q_call = _block32_kernels(8192, 1280)["prefill"]
        tile = _wo_a_tile(None, 2, 4096)
        if tile.pop("split"):
            raise RuntimeError("Paired WO-A requires the non-split prefill tile")
        self.a_call = prepare.call(
            fp8w_bf16_gemm_cast, 1024, 4096, 2, shards=_WO_A_SHARDS,
            **{**_WO_A_COMMON, **tile},
        )
        self.calls = [
            self.q_call, self.a_call,
            rope_call(16, 512, layer.rotary_emb.cos_sin_cache.shape[1], 1, False),
        ]

    def bind(self, layer, mla):
        import torch
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tp_group,
            tensor_model_parallel_all_gather,
        )
        from spark_ds41.model.sp_prefill import _tp_pynccl_comm
        from . import prepare

        self.rank = get_tensor_model_parallel_rank()
        self.comm = _tp_pynccl_comm()
        if self.comm is None:
            raise RuntimeError("TP8 paired prefill needs an active TP PyNCCL communicator")
        self.mla = mla
        self.q_gemm = prepare.launch(self.q_call)
        self.a_gemm = prepare.launch(self.a_call)
        q = layer.wq_b
        wo = layer._wo_projection_weights
        if wo.sp_shards is None or not getattr(q, "tilelang_weight_packed", False):
            raise RuntimeError("TP8 paired prefill expects SP WO-B shards and packed Q-B")
        # Q-B is packed in whole 128-row tiles along N. Concatenation along
        # its leading dimension preserves that layout. WO-A is row-major.
        # Gather bytes to preserve E4M3 values and packed uint32 scale words.
        first = self.rank % 4
        torch.distributed.barrier(group=get_tp_group().cpu_group)

        def pair(t):
            data = t.detach().contiguous().view(torch.uint8)
            full = tensor_model_parallel_all_gather(data, dim=0).view(8, *data.shape)
            return torch.cat((full[first], full[first + 4]), dim=0).view(t.dtype)

        self.wq = pair(q.tilelang_weight)
        self.wq_sf = pair(q.tilelang_weight_sf)
        self.wa = pair(wo.a.weight)
        self.wa_sf = pair(wo.a.tilelang_weight_sf)
        self.sinks = pair(layer.attn_sink)
        self.log_first = self.rank == 0 and layer.layer_id == 0
        if self.log_first:
            self.logger.info("TP8 paired prefill bound, min_rows=%d", _MIN_ROWS)

    def eligible(self, sp, swa, rows):
        return (
            sp is not None and sp.world_size == 8 and sp.rank == self.rank
            and sp.num_tokens == rows and rows >= _MIN_ROWS
            and swa is not None and not swa.is_decode
            and not getattr(swa, "num_decode_tokens", 0)
        )

    def query(self, layer, q_cast, positions, rows):
        import torch

        span = query_slice(self.rank, rows)
        if self.log_first:
            self.logger.info("TP8 paired prefill active, rows=%d heads=16", rows)
            self.log_first = False
        out = torch.empty(
            (span.stop - span.start, 8192), dtype=torch.bfloat16, device=positions.device
        )
        self.q_gemm(
            q_cast.values[span], self.wq, q_cast.scales[span].view(torch.uint32),
            self.wq_sf, out,
        )
        return layer._rope(out.view(-1, 16, 512), positions[span], "q")

    def attend(self, layer, rows, q, output, positions, swa_indices, swa_lengths, **idx):
        layer._tilelang()  # retain the normal cache-page validation
        span = query_slice(self.rank, rows)
        indexed = {}
        if idx:
            indexed = dict(
                idx_cache=layer._owner().kv_cache,
                idx_indices=idx["indexed_indices"][span],
                idx_lengths=idx["indexed_lengths"][span],
                idx_page_table=idx["indexed_page_table"][span],
            )
        # Slice only query metadata. Page IDs and indices still address the
        # entire cache, including prior chunks and the other half's history.
        self.mla.run(
            q, layer.swa_cache_layer.kv_cache, swa_indices[span], swa_lengths[span],
            self.sinks, positions[span], layer.rotary_emb.cos_sin_cache, output,
            kernel="extend", **indexed,
        )

    def project(self, wo, output, sp):
        import torch
        from . import collectives, columns

        local = sp.local_rows
        rows = output.shape[0]
        device = output.device
        values = torch.empty((4 * local, 2048), dtype=torch.float8_e4m3fn, device=device)
        scales = torch.empty((4 * local, 64), dtype=torch.uint8, device=device)
        self.a_gemm(
            output.view(rows, 8192), self.wa, self.wa_sf, values[:rows], scales[:rows]
        )
        if rows < 4 * local:
            columns.zero_(values[rows:])
            columns.zero_(scales[rows:])

        def packets(t):
            send = t.view(torch.uint8).view(4, local, 2, -1).transpose(1, 2).contiguous()
            return send, torch.empty_like(send)

        x, sf = packets(values), packets(scales)
        _exchange(self.comm, self.rank, x, sf)
        # Source s supplies WO-B shards s and s+4. Preserve the original
        # eight distinct BF16 roundings and the caller's rank-order reduction.
        parts = torch.empty((8, local, wo.hidden), dtype=torch.bfloat16, device=device)
        for rank in range(8):
            loc = (rank % 4, rank // 4)
            wo._project_sp_shard(
                rank, x[1][loc].view(values.dtype), sf[1][loc],
                parts[rank], sp.real_rows, local,
            )
        if sp.unreduced:
            return parts
        return collectives.rank_order_sum(list(parts.unbind(0)))

    def verify(self, layer, result, reference, sp):
        """Debug run only. Compare even signed zeros and fail together on all ranks."""
        import torch
        from vllm.distributed import get_tp_group
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        expected = layer._wo_projection_weights.project_sp(reference, sp)
        with gpu_sync_allowed():
            mismatch = not torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
        with torch.inference_mode(False):
            failed = torch.tensor([int(mismatch)], device="cpu", dtype=torch.int32)
            torch.distributed.all_reduce(failed, group=get_tp_group().cpu_group)
        if failed.item():
            raise RuntimeError(
                f"TP8 paired prefill layer {layer.layer_id} differs on {failed.item()} ranks"
            )
        if self.check_once:
            self.check = False
        if self.rank == 0:
            self.logger.info(
                "TP8 paired prefill bitwise match, layer=%d rows=%d",
                layer.layer_id, sp.num_tokens,
            )
