"""Qwen4 sparse GQA microbenchmark with rotating paged KV selections.

The default covers verify batches 1..32 (four query rows per request). Use
--tokens-per-request 1 for decode. Times include attention and split reduction.
--tp-size selects TP1 (16Q/2KV), TP2 (8Q/1KV, default) or TP4 (4Q/1KV).
--baseline-source can point to this module's pre-change sparse_attn_decode.py.
Logical KV GB/s counts repeated selections; it is not a measured HBM counter.
"""

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

import torch

from sglang.srt.layers.attention.qsa import sparse_attn_decode


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_case(batch, tokens_per_request, context, capacity, device, query_heads=8):
    rows = batch * tokens_per_request
    q = torch.randn(rows, query_heads, 256, dtype=torch.bfloat16, device=device)
    pages = torch.randperm(capacity // 64, device=device)[
        : batch * context // 64
    ].reshape(batch, -1)
    table = (pages[:, :, None] * 64 + torch.arange(64, device=device)).reshape(
        batch, context
    ).int()
    requests = (
        torch.arange(rows, dtype=torch.int32, device=device) // tokens_per_request
    )
    lengths = (
        context
        - tokens_per_request
        + torch.arange(rows, dtype=torch.int32, device=device) % tokens_per_request
        + 1
    )
    block_count = (context - tokens_per_request) // 4
    blocks = torch.rand(
        rows, block_count, dtype=torch.float32, device=device
    ).argsort(1)
    blocks = blocks[:, :512]
    indices = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    selected = blocks.shape[1] * 4
    indices[:, :selected] = (
        blocks[:, :, None] * 4 + torch.arange(4, device=device)
    ).reshape(rows, selected).int()
    # Unused full-block columns remain padding; keep tails after the full selection.
    for offset in range(3):
        indices[:, selected + offset] = torch.where(
            lengths % 4 > offset, lengths // 4 * 4 + offset, -1
        )
    return q, indices, table, requests, lengths


def reference(case, keys, values):
    q, indices, table, requests, lengths = case
    valid = (indices >= 0) & (indices < lengths[:, None])
    slots = table[requests.long()[:, None], indices.clamp_min(0).long()]
    k = keys[slots.long()].float()
    v = values[slots.long()].float()
    kv_heads = keys.shape[1]
    grouped_q = q.float().reshape(q.shape[0], kv_heads, -1, q.shape[2])
    scores = torch.einsum("thgd,tnhd->thgn", grouped_q, k) * (256**-0.5)
    probabilities = scores.masked_fill(
        ~valid[:, None, None, :], float("-inf")
    ).softmax(-1)
    return torch.einsum("thgn,tnhd->thgd", probabilities, v).reshape_as(q)


def capture(module, cases, keys, values):
    workspace = module.SparsePagedGQAWorkspace()

    def run(case):
        q, indices, table, requests, lengths = case
        return module.qsa_sparse_paged_gqa(
            q,
            keys,
            values,
            indices,
            table,
            requests,
            sequence_lengths=lengths,
            workspace=workspace,
        )

    for case in cases:
        run(case)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [run(case) for case in cases]
    return graph, outputs, workspace


def time_graph(graph, replays):
    for _ in range(4):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / replays


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp-size", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=list(range(1, 33))
    )
    parser.add_argument("--tokens-per-request", type=int, choices=(1, 4), default=4)
    parser.add_argument("--context-length", type=int, default=8000)
    parser.add_argument("--kv-pool-gib", type=float, default=8)
    parser.add_argument("--rotations", type=int, default=16)
    parser.add_argument("--replays", type=int, default=40)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--baseline-source", type=Path)
    parser.add_argument("--candidate-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-dir", type=Path)
    args = parser.parse_args()
    if (
        min(args.batch_sizes) < 1
        or args.context_length < 2048 + args.tokens_per_request
        or args.kv_pool_gib <= 0
        or min(args.rotations, args.replays, args.trials) < 1
    ):
        parser.error(
            "positive sizes/counts and context >= 2048 + query width are required"
        )
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    if torch.version.hip is None or not properties.gcnArchName.startswith("gfx942"):
        parser.error("this benchmark requires gfx942")
    torch.manual_seed(321)
    current = sparse_attn_decode
    if args.candidate_source is not None:
        current = load_source("qsa_candidate", args.candidate_source)
    modules = [("current", current)]
    if args.baseline_source is not None:
        baseline = load_source("qsa_baseline", args.baseline_source)
        modules.insert(0, ("baseline", baseline))

    query_heads = 16 // args.tp_size
    kv_heads = max(1, 2 // args.tp_size)
    capacity = int(args.kv_pool_gib * 1024**3 / (2 * kv_heads * 256 * 2)) // 64 * 64
    context = (args.context_length + 63) // 64 * 64
    if capacity < max(args.batch_sizes) * context:
        parser.error("increase --kv-pool-gib to hold the batch's full contexts")
    keys = torch.randn(capacity, kv_heads, 256, dtype=torch.bfloat16, device=device)
    values = torch.randn_like(keys)
    results = []
    for batch in args.batch_sizes:
        cases = [
            make_case(
                batch, args.tokens_per_request, context, capacity, device, query_heads
            )
            for _ in range(args.rotations)
        ]
        expected = reference(cases[0], keys, values)
        captures = [capture(module, cases, keys, values) for _, module in modules]
        samples = [[] for _ in modules]
        for trial in range(args.trials):
            order = list(range(len(modules)))
            if trial % 2:
                order.reverse()
            for index in order:
                samples[index].append(
                    time_graph(captures[index][0], args.replays) / args.rotations
                )
        rows = batch * args.tokens_per_request
        selected = (cases[0][1] >= 0).sum().item()
        for (name, _), capture_result, measurements in zip(modules, captures, samples):
            torch.testing.assert_close(
                capture_result[1][0].float(), expected, atol=3e-3, rtol=2e-2
            )
            latency = statistics.median(measurements)
            result = dict(
                implementation=name,
                tp_size=args.tp_size,
                query_heads=query_heads,
                kv_heads=kv_heads,
                batch=batch,
                tokens_per_request=args.tokens_per_request,
                rows=rows,
                context=context,
                kv_pool_gib=args.kv_pool_gib,
                rotations=args.rotations,
                latency_us=latency,
                samples_us=measurements,
                logical_kv_gbs=selected * kv_heads * 256 * 2 * 2 / latency / 1000,
            )
            results.append(result)
            print(json.dumps(result), flush=True)
            if args.profile_dir is not None:
                args.profile_dir.mkdir(parents=True, exist_ok=True)
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as profiler:
                    for _ in range(4):
                        capture_result[0].replay()
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(
                    str(
                        args.profile_dir
                        / f"{name}-tp{args.tp_size}-b{batch}-t{rows}.json"
                    )
                )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
        del captures, capture_result, cases, expected
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
