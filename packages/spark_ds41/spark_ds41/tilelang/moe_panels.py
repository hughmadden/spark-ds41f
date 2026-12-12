# SPDX-License-Identifier: Apache-2.0
"""Pipeline TP8 prefill routed expert down-projection columns.

The ordinary dispatch, gate/up, expert weights and shared addend are used
once. Each down CTA still performs its entire K reduction. A contiguous
panel of hidden columns can be sent to its eight SP destinations while the
next panel is being produced. The side stream never reads the routed arena.
"""
import os

MIN_ROWS = 8192


def panel_count(plan):
    raw = os.getenv("VLLM_DS41_TP8_MOE_PANELS", "0")
    if raw == "0":
        return 0
    if raw not in ("2", "4"):
        raise ValueError("VLLM_DS41_TP8_MOE_PANELS must be 0, 2 or 4")
    # Local K is deliberately excluded. The short final shard must
    # participate in exactly the same exchanges as the wide shards.
    if (
        plan.hidden != 5120 or plan.topk != 6 or plan.num_experts != 384
        or plan.block_N != 128
        or plan.slot_map or not plan.narrow_codes
        or (plan.max_rows is not None and plan.max_rows < MIN_ROWS)
    ):
        return 0
    return int(raw)


def eligible(sp, rows):
    return (
        sp is not None and sp.unreduced and sp.world_size == 8
        and rows == sp.num_tokens and MIN_ROWS <= rows <= 65535
    )


def start(plan, rows):
    import torch
    from spark_ds41.model import sp_prefill

    sp = sp_prefill.current()
    if not eligible(sp, rows) or torch.cuda.is_current_stream_capturing():
        return None
    return PanelExchange(plan, sp)


class PanelExchange:
    """Held by the existing deferred-combine hook for one forward only."""

    def __init__(self, plan, sp):
        self.plan = plan
        self.sp = sp
        self.panels = len(plan.panel_down)
        self.width = plan.hidden // self.panels
        mode = os.getenv("VLLM_DS41_TP8_MOE_PANELS_CHECK", "0")
        if mode not in ("0", "first", "1"):
            raise ValueError("VLLM_DS41_TP8_MOE_PANELS_CHECK must be 0, first or 1")
        self.check = mode == "1" or (
            mode == "first" and not getattr(plan, "_panels_checked", False)
        )

    def first_down(self, *args):
        # The caller retains its arena until the deferred combine returns.
        self.args = args
        self.plan.panel_down[0](*args)

    def bind(self, dispatch, layout, shared):
        self.dispatch = dispatch
        self.layout = layout
        self.shared = shared
        return self

    def exchange_panels(self, sp, row_shape, dtype, device, then):
        import torch
        from spark_ds41.model import sp_prefill
        from vllm.logger import init_logger
        from . import columns

        if sp != self.sp or tuple(row_shape) != (self.plan.hidden,) or dtype != torch.bfloat16:
            raise RuntimeError("unexpected SP geometry for TP8 expert panels")
        if self.shared is None or self.shared.dtype != dtype:
            raise RuntimeError("TP8 expert panels expect folded BF16 shared rows")
        announce = sp.rank == 0 and not getattr(self.plan, "_panels_active", False)
        if announce or self.check:
            logger = init_logger(__name__)
        if announce:
            logger.info(
                "TP8 expert panels active, rows=%d panels=%d K=%d",
                sp.num_tokens, self.panels, self.plan.intermediate,
            )
            self.plan._panels_active = True
        # Same scratch footprint as the ordinary SP exchange. After the join
        # the send allocation is dead and can hold the ordered final output.
        sends = torch.empty(
            (self.panels, sp.world_size, sp.local_rows, self.width),
            device=device, dtype=dtype,
        )
        received = torch.empty_like(sends)
        main = torch.cuda.current_stream(device)
        side = sp_prefill._side_stream(device)
        try:
            for i in range(self.panels):
                if i:
                    self.plan.panel_down[i](*self.args)
                chunk = sends[i].view(sp.padded_rows, self.width)
                self.plan.panel_combine[i](
                    self.args[-1], self.layout["route_pos"], self.shared[:sp.num_tokens],
                    chunk[:sp.num_tokens],
                )
                columns.zero_(chunk[sp.num_tokens:])
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    sp.exchange_into(sends[i], received[i])
                # exchange_into excludes self. Copy only this rank's chunk.
                received[i, sp.rank].copy_(sends[i, sp.rank])
            if then is not None:
                then()
        finally:
            main.wait_stream(side)
        parts = sends.view(sp.world_size, sp.local_rows, self.plan.hidden)
        torch.cat(received.unbind(0), dim=-1, out=parts)
        del received
        if self.check:
            self.verify(parts, device, logger)
        return parts

    def verify(self, parts, device, logger):
        """Compare every received rank's partial to the stock unsplit path."""
        import torch
        from spark_ds41.model import sp_prefill
        from vllm.distributed import get_tp_group
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        self.plan.prefill_down(*self.args)

        def combine(start, stop, out):
            self.dispatch.combine(
                self.args[-1], self.layout, out, shared=self.shared, start=start, stop=stop
            )

        ref = self.sp.project_reduce_scatter(
            combine, (self.plan.hidden,), torch.bfloat16, device,
            slices=sp_prefill.moe_slices(self.sp.num_tokens), per_block=True,
        )
        with gpu_sync_allowed():
            mismatch = not torch.equal(ref.view(torch.uint8), parts.view(torch.uint8))
        with torch.inference_mode(False):
            failed = torch.tensor([int(mismatch)], dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(failed, group=get_tp_group().cpu_group)
        if failed.item():
            raise RuntimeError(f"TP8 expert panels differ on {failed.item()} ranks")
        self.plan._panels_checked = True
        if self.sp.rank == 0:
            logger.info(
                "TP8 expert panels bitwise match, rows=%d panels=%d K=%d",
                self.sp.num_tokens, self.panels, self.plan.intermediate,
            )
