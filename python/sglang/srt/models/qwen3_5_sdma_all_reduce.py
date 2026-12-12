"""Qwen3.5 MoE TP2 prefill: layer all-reduces over SDMA, pipelined in row chunks.

At TP2 an all-reduce is "push the partial to the peer, then add", so the residual
stays replicated:

    out_proj / o_proj per row chunk -> push the chunk to the peer (SDMA)
    per landed chunk: rank 0 rows + rank 1 rows -> add + RMSNorm -> MoE -> push
    next layer: per landed chunk -> add + input RMSNorm

Copies run on the SDMA engines under the next chunk's compute. Batches that do not
qualify (see maybe_create / eligible) keep the all-reduce.
"""

from __future__ import annotations

import logging
from typing import Iterator, List, Optional, Tuple

import torch
from torch import nn

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Measured on MI308X TP2: chunking only pays from 8k tokens (2 chunks), 4 chunks from 16k;
# inside a breakable prefill graph (no host-launched waits) it pays from 3k.
_DEFAULT_MIN_TOKENS = 8192
_GRAPH_MIN_TOKENS = 3072
_FOUR_CHUNK_TOKENS = 16384
_MOE_MODEL_TYPE = "qwen3_5_moe_text"


class _Plan:
    """Row chunks of one pipelined forward. `pending` hands the in-flight
    projection all-reduce from the patched out_proj / o_proj to the layer loop."""

    __slots__ = ("num_tokens", "bounds", "pending", "start")

    def __init__(self, *, num_tokens: int, chunks: int):
        cuts = [num_tokens * i // chunks for i in range(chunks + 1)]
        self.num_tokens = num_tokens
        self.bounds: List[Tuple[int, int]] = [
            (a, b) for a, b in zip(cuts, cuts[1:]) if b > a
        ]
        self.pending: Optional[_PendingAllReduce] = None
        # Hub put count when this forward began; waits are relative to it.
        self.start = 0


class _PendingAllReduce:
    """This rank's partial rows are being pushed chunk by chunk; `chunks()` waits
    for each peer chunk and yields (r0, r1, summed rows)."""

    def __init__(self, *, ag, writer, plan: _Plan):
        self._ag = ag
        self._writer = writer
        self._plan = plan

    def chunks(self) -> Iterator[Tuple[int, int, torch.Tensor]]:
        num_tokens = self._plan.num_tokens
        buf = self._ag._buf[self._writer._slot, : 2 * num_tokens]
        first = self._writer._expected - len(self._plan.bounds) - self._plan.start
        peer = 1 - self._ag._rank
        for i, (r0, r1) in enumerate(self._plan.bounds):
            self._ag._mori.wait_relative(offset=first + i + 1, only=peer)
            # Rank 0 rows + rank 1 rows on both ranks keeps the replicas bit-identical.
            yield r0, r1, buf[r0:r1] + buf[num_tokens + r0 : num_tokens + r1]


class Qwen35SdmaAllReduce:
    """Owned by a Qwen3.5 MoE model whose decoder stack can take the SDMA path."""

    def __init__(self, *, hidden_size: int):
        self._hidden_size = hidden_size
        # These switches default for Qwen3.8; Qwen3.5 follows them only when set.
        rs_chunks = envs.SGLANG_QWEN4_SP_SDMA_RS_CHUNKS
        min_tokens = envs.SGLANG_QWEN4_SEQ_PARALLEL_MIN_TOKENS
        self._fixed_chunks = rs_chunks.get() if rs_chunks.is_set() else None
        if self._fixed_chunks is not None and self._fixed_chunks < 1:
            raise ValueError(
                f"SGLANG_QWEN4_SP_SDMA_RS_CHUNKS must be >= 1, got {self._fixed_chunks}"
            )
        self._min_tokens = (
            min_tokens.get() if min_tokens.is_set() else _DEFAULT_MIN_TOKENS
        )
        self._wrapped: List[nn.Module] = []
        self._capacity = 0
        self._ag = None
        self._usable: Optional[bool] = None
        self._active: Optional[_Plan] = None

    @staticmethod
    def maybe_create(config) -> Optional[Qwen35SdmaAllReduce]:
        from sglang.srt.runtime_context import get_lora, get_parallel, get_spec
        from sglang.srt.utils import is_hip

        par = get_parallel()
        if not (
            is_hip()
            and envs.SGLANG_QWEN4_SP_SDMA_RS.get()
            and config.model_type == _MOE_MODEL_TYPE
            and par.tp_size == 2
            and par.attn_tp_size == 2
            # MTP drafts break on this path; LoRA wrappers bypass the chunked push.
            and get_spec().speculative_algorithm is None
            and not (get_lora().enable_lora or get_lora().lora_paths)
        ):
            return None
        return Qwen35SdmaAllReduce(hidden_size=config.hidden_size)

    def wrap_projection(self, proj: nn.Module) -> None:
        """Under an active plan, the row-parallel projection runs per row chunk and
        pushes each chunk's partial; the layer loop reads it from `plan.pending`."""
        plain_forward = proj.forward
        self._wrapped.append(proj)

        def forward(x: torch.Tensor):
            plan = self._active
            if plan is None or x.dim() != 2 or x.shape[0] != plan.num_tokens:
                return plain_forward(x)
            writer = self._begin(plan)
            for r0, r1 in plan.bounds:
                writer.push(r0, r1, plain_forward(x[r0:r1])[0])
            plan.pending = _PendingAllReduce(ag=self._ag, writer=writer, plan=plan)
            # Unread: the caller only returns it up to the layer loop.
            return x.new_empty(x.shape[0], proj.output_size), None

        proj.forward = forward

    def eligible(
        self, *, model, forward_batch, num_tokens: int, hidden_states_dtype, deepstack
    ) -> bool:
        from sglang.srt.layers.moe import get_moe_a2a_backend
        from sglang.srt.layers.moe.utils import post_experts_output_is_complete
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.model_executor.runner import get_is_capture_mode
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            is_in_breakable_cuda_graph,
        )
        from sglang.srt.runtime_context import get_schedule

        # Captured only by breakable prefill graphs: the waits are replayable.
        capturing = get_is_capture_mode()
        in_graph = capturing and is_in_breakable_cuda_graph()
        if (
            forward_batch.forward_mode != ForwardMode.EXTEND
            or (capturing and not in_graph)
            or torch.compiler.is_compiling()
            or num_tokens < (_GRAPH_MIN_TOKENS if in_graph else self._min_tokens)
            or num_tokens > get_schedule().max_prefill_tokens
            or hidden_states_dtype != torch.bfloat16
            or not get_moe_a2a_backend().is_none()
            or post_experts_output_is_complete(is_tp_path=True)
            or not (model.pp_group.is_first_rank and model.pp_group.is_last_rank)
            or model.layers_to_capture
            or (deepstack is not None and deepstack.numel() > 0)
        ):
            return False
        if self._usable is None:
            self._usable = self._projections_intact(model) and self._init_sdma()
        return self._usable and num_tokens <= self._capacity

    def _projections_intact(self, model) -> bool:
        """The forward relies on every out_proj / o_proj still being a wrapped module."""
        from .qwen3_5 import Qwen3_5AttentionDecoderLayer, Qwen3_5LinearDecoderLayer

        wrapped = {id(m) for m in self._wrapped}
        for layer in model.layers[model.start_layer : model.end_layer]:
            if isinstance(layer, Qwen3_5LinearDecoderLayer):
                proj = layer.linear_attn.out_proj
            elif isinstance(layer, Qwen3_5AttentionDecoderLayer):
                proj = layer.o_proj
            else:
                proj = None
            if proj is None or id(proj) not in wrapped:
                logger.warning(
                    "Qwen3.5 SDMA all-reduce disabled: layer %d's projection was "
                    "replaced after wrapping; keeping the all-reduce",
                    layer.layer_id,
                )
                return False
        return True

    def _init_sdma(self) -> bool:
        """Collective over the TP group: both ranks reach it on the same forward."""
        from sglang.srt.distributed.parallel_state import get_attn_tp_group
        from sglang.srt.layers.sdma_mori import sdma_available, sdma_group_usable
        from sglang.srt.layers.sdma_reduce_scatter import SdmaAllGather
        from sglang.srt.runtime_context import get_schedule

        cpu_group = get_attn_tp_group().cpu_group
        device = torch.device("cuda", torch.cuda.current_device())
        # sdma_available() is per rank; agree before the group collective.
        local_ok = torch.tensor([int(sdma_available())], dtype=torch.int32)
        torch.distributed.all_reduce(
            local_ok, op=torch.distributed.ReduceOp.MIN, group=cpu_group
        )
        if not (local_ok.item() and sdma_group_usable(cpu_group, device)):
            return False
        sched = get_schedule()
        self._capacity = sched.max_prefill_tokens
        if sched.chunked_prefill_size and sched.chunked_prefill_size > 0:
            self._capacity = min(self._capacity, sched.chunked_prefill_size)
        # Rank k's partial row r lands at row k * T + r.
        self._ag = SdmaAllGather(
            capacity_tokens=2 * self._capacity,
            hidden_size=self._hidden_size,
            dtype=torch.bfloat16,
            device=device,
            cpu_group=cpu_group,
        )
        logger.info(
            "Qwen3.5 TP2 prefill: all-reduces over SDMA in %s row chunks "
            "(batches of %d to %d tokens, %.0f MiB of receive buffers)",
            self._fixed_chunks or f"2 / 4 (4 from {_FOUR_CHUNK_TOKENS} tokens)",
            self._min_tokens,
            self._capacity,
            self._ag._buf.numel() * self._ag._buf.element_size() / 2**20,
        )
        return True

    def _chunks_for(self, num_tokens: int) -> int:
        if self._fixed_chunks:
            return self._fixed_chunks
        return 4 if num_tokens >= _FOUR_CHUNK_TOKENS else 2

    def _begin(self, plan: _Plan):
        return self._ag.begin(
            num_tokens=2 * plan.num_tokens,
            local_rows=plan.num_tokens,
            pushes=len(plan.bounds),
        )

    def forward_layers(self, *, model, positions, hidden_states, forward_batch):
        """The decoder stack and the final norm with pipelined SDMA all-reduces.

        Double-buffer safety: a rank pushes all-reduce n only after it received all
        of n - 1, which its peer posts after it finished reading n - 2 (same slot)."""
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )

        plan = _Plan(
            num_tokens=hidden_states.shape[0],
            chunks=self._chunks_for(hidden_states.shape[0]),
        )
        plan.start = self._ag._mori.received
        residual = hidden_states.clone()
        x = model.layers[model.start_layer].input_layernorm(hidden_states)
        self._active = plan
        try:
            for layer_idx in range(model.start_layer, model.end_layer):
                layer = model.layers[layer_idx]
                with get_global_expert_distribution_recorder().with_current_layer(
                    layer_idx
                ):
                    attn_ar = self._attention(layer, plan, x, positions, forward_batch)
                    mlp_ar = self._moe(layer, plan, attn_ar, residual, forward_batch)
                next_norm = (
                    model.layers[layer_idx + 1].input_layernorm
                    if layer_idx + 1 < model.end_layer
                    else model.norm
                )
                x = torch.empty_like(residual)
                for r0, r1, summed in mlp_ar.chunks():
                    _add_norm_rows(next_norm, summed, residual, x, rows=slice(r0, r1))
            # Even per forward, so every forward (eager or replayed) starts on slot 0.
            pushes = self._ag._mori.received - plan.start
            if pushes // len(plan.bounds) % 2:
                raise RuntimeError("Qwen3.5 SDMA all-reduce: odd all-reduce count")
            self._ag._mori.base.add_(pushes)
        except BaseException:
            # Peer counters may be out of step now.
            self._usable = False
            raise
        finally:
            self._active = None
        return x

    def _attention(self, layer, plan, x, positions, forward_batch) -> _PendingAllReduce:
        from .qwen3_5 import Qwen3_5LinearDecoderLayer

        plan.pending = None
        if isinstance(layer, Qwen3_5LinearDecoderLayer):
            layer.linear_attn(x, forward_batch)
        else:
            layer.self_attention(
                positions=positions, hidden_states=x, forward_batch=forward_batch
            )
        if plan.pending is None:
            raise RuntimeError("Qwen3.5 SDMA all-reduce: the projection did not push")
        return plan.pending

    def _moe(self, layer, plan, attn_ar, residual, forward_batch) -> _PendingAllReduce:
        from sglang.srt.runtime_context import get_forward

        normed = torch.empty_like(residual)
        writer = self._begin(plan)
        # The MoE returns its partial sum; the pushes do the all-reduce.
        with get_forward().scoped(mlp_reduce_scatter=True):
            for r0, r1, summed in attn_ar.chunks():
                rows = slice(r0, r1)
                _add_norm_rows(
                    layer.post_attention_layernorm, summed, residual, normed, rows=rows
                )
                writer.push(r0, r1, layer.mlp(normed[rows], forward_batch))
        return _PendingAllReduce(ag=self._ag, writer=writer, plan=plan)


def _add_norm_rows(norm, summed, residual, out, *, rows: slice) -> None:
    """residual[rows] += summed; out[rows] = norm(residual[rows])."""
    res = residual[rows]
    normed, new_res = norm(summed, res)
    if new_res.data_ptr() != res.data_ptr():
        res.copy_(new_res)
    out[rows].copy_(normed)
