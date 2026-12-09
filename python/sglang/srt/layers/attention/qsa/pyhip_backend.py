"""Direct gfx942 PyHIP operators; SGLang retains projection and cache ownership."""

from __future__ import annotations

import functools
import logging

import torch

from sglang.srt.distributed import get_attn_tp_group
from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_rope_position_matrix,
)
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.mrope import (
    MRotaryEmbedding,
    YaRNScalingMRotaryEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

logger = logging.getLogger(__name__)

# MI308X: indexer ~1.06e-5 us per row and key, TP2 all-gather ~0.087 us per row,
# so TP2 breaks even near 16k keys per row; these keep a 2x margin.
_SPLIT_MIN_ROWS = 2048
_SPLIT_MIN_KEYS_PER_ROW = 32768


def _worth_splitting(*, lengths, extends):
    rows = sum(extends)
    # Row i of a request sees (prefix + i + 1) // 4 compressed keys.
    keys = sum(e * (2 * s - e + 1) for s, e in zip(lengths, extends)) // 8
    return rows >= _SPLIT_MIN_ROWS and keys >= _SPLIT_MIN_KEYS_PER_ROW * rows


def _split_prefill(run, *, group, rows, device, q_out=None):
    """Select this rank's equal share of the rows, then all-gather all shares."""
    share = -(-rows // group.world_size)
    first = share * group.rank_in_group
    out = torch.empty(
        (share * group.world_size, 2051), dtype=torch.int32, device=device
    )
    run(row_range=(min(first, rows), min(first + share, rows)), out=out, q_out=q_out)
    # In place: this rank's rows already sit at its share of out.
    group.all_gather_into_tensor(out, out[first : first + share])
    return out[:rows]


class PyHIPAttention:
    def __init__(self):
        from pyhip.ops.qsa.flydsl.attention import attention

        self.attention = attention
        self.validate = envs.SGLANG_TEST_PYHIP_QSA.get()
        self.checked_layouts = set()

    @staticmethod
    def can_use_for_forward(*, q, k, v, indices, layer, forward_mode, kwargs):
        return (
            forward_mode == ForwardMode.EXTEND
            and not get_is_capture_mode()
            and not torch.compiler.is_compiling()
            and not torch.cuda.is_current_stream_capturing()
            and get_tc_piecewise_forward_context() is None
            # Match PyHIP's GQA contract instead of Qwen3.8's TP head counts.
            and layer.tp_k_head_num == layer.tp_v_head_num
            and layer.tp_k_head_num > 0
            and layer.tp_q_head_num % layer.tp_k_head_num == 0
            and 1 <= layer.tp_q_head_num // layer.tp_k_head_num <= 16
            and layer.head_dim == layer.v_head_dim == 256
            and layer.logit_cap == 0
            and layer.sliding_window_size == -1
            and not layer.is_cross_attention
            and layer.pos_encoding_mode == "NONE"
            and not any(value is not None for value in kwargs.values())
            and indices.shape == (q.shape[0], 2051)
            and q.shape[0] > 0
            and all(
                t is not None
                and t.ndim == 3
                and t.shape[-1] == 256
                and t.dtype == torch.bfloat16
                and t.device == q.device
                and not t.requires_grad
                and t.numel() * t.element_size() < 2**31
                for t in (q, k, v)
            )
        )

    @staticmethod
    def can_read_kv_slots(*, key_buffer, value_buffer, slots):
        """Whether PyHIP can read this layer's K/V pool in place through ``slots``."""
        return (
            slots.dtype == torch.int32
            and slots.ndim == 1
            and slots.is_contiguous()
            and slots.device == key_buffer.device
            and key_buffer.shape == value_buffer.shape
            and key_buffer.is_contiguous()
            and value_buffer.is_contiguous()
        )

    def forward(
        self,
        *,
        q,
        k,
        v,
        indices,
        query_lens,
        prefix_lens,
        scale,
        layer_id,
        kv_slots=None,
    ):
        # With kv_slots, k/v are the layer's token pool and kv_slots maps packed context tokens to it.
        output = self.attention(
            q,
            k,
            v,
            indices,
            query_lens=query_lens,
            prefix_lens=prefix_lens,
            softmax_scale=scale,
            kv_slots=kv_slots,
        )
        layout = (layer_id, tuple(query_lens), tuple(prefix_lens), q.shape[1], scale)
        if self.validate and layout not in self.checked_layouts:
            from sglang.test.qsa_validation import check_attention

            if kv_slots is not None:
                k, v = k.index_select(0, kv_slots), v.index_select(0, kv_slots)
            check_attention(
                q=q,
                k=k,
                v=v,
                indices=indices,
                output=output,
                query_lens=query_lens,
                prefix_lens=prefix_lens,
                scale=scale,
            )
            self.checked_layouts.add(layout)
            logger.info(
                "PyHIP QSA attention checked: layer=%s queries=%s prefixes=%s",
                layer_id,
                query_lens,
                prefix_lens,
            )
        return output


class PyHIPIndexer:
    def __init__(self):
        from pyhip.ops.qsa.flydsl import indexer

        self.runtime = indexer
        self.validation = None
        if envs.SGLANG_TEST_PYHIP_QSA.get():
            from sglang.test.qsa_validation import IndexerValidation

            self.validation = IndexerValidation()
        self.split_group = None
        if envs.SGLANG_OPT_PYHIP_QSA_SPLIT_INDEXER.get():
            group = get_attn_tp_group()
            if group.world_size > 1:
                self.split_group = group

    @classmethod
    def create(cls, *, indexer):
        if (
            indexer.index_n_heads,
            indexer.index_kv_heads,
            indexer.index_head_dim,
            indexer.compress_ratio,
            indexer.block_topk,
            indexer.token_topk,
        ) != (4, 1, 128, 4, 512, 2048):
            return None
        rotary = indexer.rotary_emb
        # YaRN only rescales the cos/sin cache, which the PyHIP prep reads as is.
        if type(rotary) in (MRotaryEmbedding, YaRNScalingMRotaryEmbedding):
            if rotary.mrope_interleaved_glm or len(rotary.mrope_section or ()) not in (
                0,
                3,
            ):
                return None
        elif type(rotary) is not RotaryEmbedding:
            return None
        if (
            not rotary.is_neox_style
            or rotary.rotary_dim != 64
            or not envs.SGLANG_USE_AITER.get()
        ):
            return None
        return cls()

    @staticmethod
    def can_use_for_forward(*, indexer, hidden, positions):
        cache = indexer.rotary_emb.cos_sin_cache
        return (
            hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and len(hidden) > 0
            and not torch.compiler.is_compiling()
            and positions.dtype == torch.int64
            and positions.ndim in (1, 2)
            and positions.shape[-1] == len(hidden)
            and positions.stride(-1) == 1
            and (positions.ndim == 1 or positions.shape[0] == 3)
            # FP32-cache native prep has different rounding; retain that path.
            and cache.dtype == torch.bfloat16
            and cache.shape[1] == 64
            and cache.device == hidden.device
            and cache.is_contiguous()
            and all(
                w.dtype == torch.bfloat16
                and w.device == hidden.device
                and w.is_contiguous()
                for w in (indexer.q_layernorm.weight, indexer.k_layernorm.weight)
            )
        )

    @staticmethod
    def _state_buffers(*, indexer, hidden, metadata):
        pool = metadata.token_to_kv_pool
        key_state = pool.get_qsa_key_state_buffer(indexer.layer_id)
        compressed = pool.get_qsa_compressed_k_buffer(indexer.layer_id)
        rope_state = pool.qsa_rope_position_buffer
        if (
            any(
                t.dtype != torch.bfloat16
                or tuple(t.shape[1:]) != (1, 128)
                or not t.is_contiguous()
                or t.device != hidden.device
                for t in (key_state, compressed)
            )
            or rope_state.dtype != torch.int64
            or tuple(rope_state.shape[1:]) != (3,)
            or not rope_state.is_contiguous()
            or rope_state.device != hidden.device
        ):
            return None
        return key_state, rope_state, compressed

    def forward(
        self, *, indexer, hidden, positions, logical, batch, metadata, state_slots
    ):
        if not self.can_use_for_forward(
            indexer=indexer, hidden=hidden, positions=positions
        ):
            return None
        if batch.forward_mode == ForwardMode.EXTEND:
            return self._prefill(
                indexer=indexer,
                hidden=hidden,
                positions=positions,
                logical=logical,
                batch=batch,
                metadata=metadata,
                state_slots=state_slots,
            )
        draft_extend = batch.forward_mode == ForwardMode.DRAFT_EXTEND_V2
        if draft_extend and getattr(
            getattr(batch, "spec_info", None), "num_front_tokens", 0
        ):
            # Widened windows need separate ring-alias validation. The
            # supported MTP window has at most compress_ratio token rows.
            return None
        if (
            batch.forward_mode == ForwardMode.DECODE
            or draft_extend
            or (
                metadata.is_cuda_graph
                and batch.forward_mode == ForwardMode.TARGET_VERIFY
            )
        ):
            return self._decode(
                indexer=indexer,
                hidden=hidden,
                positions=positions,
                logical=logical,
                metadata=metadata,
                state_slots=state_slots,
                verify=draft_extend or batch.forward_mode == ForwardMode.TARGET_VERIFY,
                draft_extend=draft_extend,
            )
        return None

    def _prefill(
        self, *, indexer, hidden, positions, logical, batch, metadata, state_slots
    ):
        if (
            metadata.is_cuda_graph
            or get_is_capture_mode()
            or torch.cuda.is_current_stream_capturing()
            or get_tc_piecewise_forward_context() is not None
            or batch.seq_lens_cpu is None
            or batch.extend_seq_lens_cpu is None
            or any(
                t is None
                for t in (
                    metadata.write_locs,
                    metadata.compress_member_rows,
                    metadata.compress_sequence_ids,
                    metadata.compress_group_positions,
                )
            )
        ):
            return None
        lengths = tuple(int(n) for n in batch.seq_lens_cpu)
        extends = tuple(int(n) for n in batch.extend_seq_lens_cpu)
        if (
            not lengths
            or len(lengths) != len(extends)
            or sum(extends) != len(hidden)
            or len(lengths) != metadata.sequence_lengths.numel()
            or any(e < 0 or s < e or (s - e) % 4 for s, e in zip(lengths, extends))
            or max(lengths)
            > min(
                indexer.rotary_emb.cos_sin_cache.shape[0],
                metadata.token_slot_table.shape[1],
            )
            or max(lengths) // 4 > self.runtime.MAX_COMPRESSED_KEYS
        ):
            return None
        buffers = self._state_buffers(indexer=indexer, hidden=hidden, metadata=metadata)
        if buffers is None:
            return None
        key_state, rope_state, compressed = buffers
        rope = metadata.extend_rope_matrix
        if rope is None:
            rope = build_rope_position_matrix(positions, len(hidden))
        state_slots = state_slots[: len(hidden)].contiguous()
        run = functools.partial(
            self.runtime.prefill_indexer,
            indexer.index_qk_proj(hidden)[0].contiguous(),
            heads=4,
            positions=positions,
            logical_positions=logical.contiguous(),
            state_slots=state_slots,
            key_state=key_state,
            rope_state=rope_state,
            write_locs=metadata.write_locs,
            member_rows=metadata.compress_member_rows,
            group_sequences=metadata.compress_sequence_ids,
            group_ends=metadata.compress_group_positions,
            rope_matrix=rope[: len(hidden)].contiguous(),
            compressed=compressed,
            token_slot_table=metadata.token_slot_table,
            cos_sin_cache=indexer.rotary_emb.cos_sin_cache,
            axis_map=indexer._rope_axis_map(hidden.device),
            q_weight=indexer.q_layernorm.weight.data,
            k_weight=indexer.k_layernorm.weight.data,
            q_eps=indexer.q_layernorm.variance_epsilon,
            k_eps=indexer.k_layernorm.variance_epsilon,
            seq_lens=lengths,
            extend_lens=extends,
        )
        if self.split_group is not None and _worth_splitting(
            lengths=lengths, extends=extends
        ):
            run = functools.partial(
                _split_prefill,
                run,
                group=self.split_group,
                rows=len(hidden),
                device=hidden.device,
            )
        with torch.profiler.record_function("pyhip_qsa.indexer.prefill"):
            if (
                self.validation is not None
                and (lengths, extends) not in self.validation.prefill_layouts
            ):
                return self.validation.prefill(
                    indexer=indexer,
                    hidden=hidden,
                    positions=positions,
                    logical=logical,
                    metadata=metadata,
                    state_slots=state_slots,
                    seq_lens=lengths,
                    extend_lens=extends,
                    run=run,
                )
            return run()

    def _supports_decode(self, *, rows, device, cache, table, lengths):
        return (
            0 < rows < 65536
            and cache.dtype == torch.bfloat16
            and cache.ndim == 4
            and tuple(cache.shape[1:]) == (16, 1, 128)
            and cache.is_contiguous()
            and cache.numel() * cache.element_size() < 2**31
            and table.dtype == torch.int32
            and table.ndim == 2
            and table.shape[0] == rows
            and table.is_contiguous()
            and 0 < table.shape[1] * 16 <= self.runtime.MAX_COMPRESSED_KEYS
            # PyHIP's FP32 decode logits, padded by 512 values, use 32-bit offsets.
            # Mirrors decode_indexer's check, which raises instead of falling back.
            #   rows            query rows (per token in verify and draft extend)
            #   table.shape[1]  compressed-K pages per row, 16 keys each
            #   + 512           the top-k reads up to the next 512-value boundary
            # Graph decode sizes the table by context_len, so PyHIP handles up to:
            #   context_len  keys/row  bytes/row  max rows
            #       262,144    65,536    256 KiB     8,191
            #     1,000,000   250,000    977 KiB     2,147
            #     1,048,576   262,144      1 MiB     2,047
            and (rows * table.shape[1] * 16 + 512) * 4 < 2**31
            and lengths.dtype == torch.int32
            and lengths.shape == (rows,)
            and lengths.is_contiguous()
            and all(t.device == device for t in (cache, table, lengths))
        )

    def _decode(
        self,
        *,
        indexer,
        hidden,
        positions,
        logical,
        metadata,
        state_slots,
        verify,
        draft_extend=False,
    ):
        if metadata.is_cuda_graph:
            if any(
                t is None
                for t in (
                    metadata.graph_write_locs,
                    metadata.graph_ring_group_locs,
                    metadata.decode_logical_positions,
                    metadata.graph_compressed_page_table,
                    metadata.graph_compressed_lengths,
                )
            ):
                return None
            groups = metadata.graph_ring_group_locs
            writes = metadata.graph_write_locs
        else:
            if draft_extend:
                if any(
                    t is None
                    for t in (
                        metadata.write_locs,
                        metadata.compress_sequence_ids,
                        metadata.req_pool_indices,
                        metadata.decode_logical_positions,
                        metadata.decode_page_table,
                        metadata.decode_lengths,
                    )
                ):
                    return None
                # Native eager plans compact completed groups and pad their
                # capacity with slot-0 writes. PyHIP needs one entry per query
                # row, including a slot-0 write for every non-boundary row.
                writes = torch.zeros(
                    len(hidden), dtype=torch.int32, device=hidden.device
                )
                writes.scatter_reduce_(
                    0,
                    metadata.compress_sequence_ids.long(),
                    metadata.write_locs,
                    reduce="amax",
                    include_self=True,
                )
                groups = build_group_ring_slots(
                    req_pool_indices=metadata.req_pool_indices,
                    group_end_positions=metadata.decode_logical_positions.long(),
                    sequence_ids=torch.arange(len(hidden), device=hidden.device),
                    compress_ratio=indexer.compress_ratio,
                )
            else:
                groups = metadata.compress_group_ring_locs
                writes = metadata.write_locs
            if any(
                t is None
                for t in (
                    writes,
                    groups,
                    metadata.decode_logical_positions,
                    metadata.decode_page_table,
                    metadata.decode_lengths,
                )
            ):
                return None
        cache, table, lengths, _ = metadata.get_decode_mqa_inputs(indexer.layer_id)
        rows = len(hidden)
        groups, writes = groups[:rows], writes[:rows]
        if not metadata.is_cuda_graph:
            # Eager metadata keeps ring slots as int64 for native tensor
            # indexing; the PyHIP decode ABI uses int32, like graph metadata.
            groups = groups.to(dtype=torch.int32).contiguous()
        if (
            not self._supports_decode(
                rows=rows,
                device=hidden.device,
                cache=cache,
                table=table,
                lengths=lengths,
            )
            or state_slots.dtype != torch.int64
            or not state_slots.is_contiguous()
            or groups.dtype != torch.int32
            or groups.shape != (rows, 4)
            or not groups.is_contiguous()
            or writes.dtype != torch.int32
            or not writes.is_contiguous()
        ):
            return None
        buffers = self._state_buffers(indexer=indexer, hidden=hidden, metadata=metadata)
        if buffers is None:
            return None
        key_state, rope_state, compressed = buffers
        state_slots = state_slots[:rows].contiguous()
        logical_positions = metadata.decode_logical_positions[:rows]
        seq_lens = metadata.get_seqlens_int32()
        run = functools.partial(
            self.runtime.decode_indexer,
            indexer.index_qk_proj(hidden)[0].contiguous(),
            positions=positions,
            logical_positions=logical_positions,
            state_slots=state_slots,
            key_state=key_state,
            rope_state=rope_state,
            write_locs=writes,
            group_locs=groups,
            compressed=compressed,
            page_table=table,
            lengths=lengths,
            cos_sin_cache=indexer.rotary_emb.cos_sin_cache,
            axis_map=indexer._rope_axis_map(hidden.device),
            q_weight=indexer.q_layernorm.weight.data,
            k_weight=indexer.k_layernorm.weight.data,
            q_eps=indexer.q_layernorm.variance_epsilon,
            k_eps=indexer.k_layernorm.variance_epsilon,
            seq_lens=seq_lens,
            verify=verify,
        )
        with torch.profiler.record_function(
            "pyhip_qsa.indexer.draft_extend"
            if draft_extend
            else "pyhip_qsa.indexer.verify" if verify else "pyhip_qsa.indexer.decode"
        ):
            if self.validation is not None:
                return self.validation.decode(
                    indexer=indexer,
                    hidden=hidden,
                    positions=positions,
                    logical=logical,
                    metadata=metadata,
                    state_slots=state_slots,
                    write_locs=writes,
                    cache=cache,
                    page_table=table,
                    lengths=lengths,
                    logical_positions=logical_positions,
                    seq_lens=seq_lens,
                    run=run,
                )
            return run()
