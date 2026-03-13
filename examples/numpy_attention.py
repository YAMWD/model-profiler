"""
Example: Profile a plain-NumPy multi-head attention implementation.

Usage:
    python examples/numpy_attention.py

Demonstrates profiling vanilla Python/NumPy code with cProfile and
tracemalloc (no deep-learning framework required). Exports metrics to
TensorBoard via SummaryWriter and produces a bottleneck analysis report.
"""

import numpy as np
import cProfile
import tracemalloc
import pstats
import io
import time
import statistics
from pathlib import Path

# ============================================================================
# Original Code (unchanged)
# ============================================================================

def softmax(x, axis=-1):
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def multi_head_attention(Q, K, V, num_heads=8):
    batch, seq_len, d_model = Q.shape
    d_k = d_model // num_heads

    def split_heads(x):
        return x.reshape(batch, seq_len, num_heads, d_k).transpose(0, 2, 1, 3)

    Q_split = split_heads(Q)
    K_split = split_heads(K)
    V_split = split_heads(V)

    scores = np.matmul(Q_split, K_split.transpose(0, 1, 3, 2)) / np.sqrt(d_k)
    attn_weights = softmax(scores)
    context = np.matmul(attn_weights, V_split)

    context = context.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)
    return context, attn_weights


# ============================================================================
# Bottleneck Analyzer
# ============================================================================

def analyze_bottlenecks(avg_timings, e2e_timing, mem_stats, batch, seq_len, d_model):
    """Analyze profiling data and return a structured bottleneck report."""
    total_op_time = sum(v[0] for v in avg_timings.values())
    avg_e2e = statistics.mean(e2e_timing)
    std_e2e = statistics.stdev(e2e_timing) if len(e2e_timing) > 1 else 0.0
    throughput = batch * 1000.0 / avg_e2e if avg_e2e > 0 else float("inf")

    # --- Latency Analysis ---
    lines = ["### Latency Bottlenecks", ""]
    sorted_ops = sorted(avg_timings.items(), key=lambda x: -x[1][0])

    lines.append("| Rank | Operation | Avg (ms) | Std (ms) | % of Total |")
    lines.append("|------|-----------|----------|----------|------------|")
    for rank, (op, (mean, std)) in enumerate(sorted_ops, 1):
        pct = mean / total_op_time * 100 if total_op_time > 0 else 0
        lines.append(f"| {rank} | `{op}` | {mean:.2f} | {std:.2f} | {pct:.1f}% |")
    lines.append("")

    dominant_op, (dom_mean, _) = sorted_ops[0] if sorted_ops else ("N/A", (0, 0))
    dom_pct = dom_mean / total_op_time * 100 if total_op_time > 0 else 0

    if dom_pct > 40:
        lines.append(
            f"**Finding:** `{dominant_op}` dominates at {dom_pct:.1f}% of computation time."
        )
        if "softmax" in dominant_op.lower():
            num_vectors = batch * 8 * seq_len
            lines.append(
                f"  Softmax computes {num_vectors:,} independent distributions, each over "
                f"{seq_len} elements. NumPy executes exp(), sum(), and division as separate "
                f"C calls with Python-level loop overhead between them."
            )
        elif "matmul" in dominant_op.lower():
            lines.append(
                f"  Matrix multiplication scales as O(n^3) for square matrices. "
                f"Consider whether reduced precision or tiled computation would help."
            )
    else:
        lines.append(
            f"**Finding:** No single dominant bottleneck. Top op `{dominant_op}` "
            f"is {dom_pct:.1f}% of total."
        )

    overhead = avg_e2e - total_op_time
    if overhead > 0 and overhead / avg_e2e > 0.1:
        lines.append(
            f"\n**Python overhead:** {overhead:.2f} ms ({overhead / avg_e2e * 100:.1f}% of e2e) "
            f"is spent outside measured operations (function calls, GC, interpreter overhead)."
        )

    # --- Memory Analysis ---
    lines += ["", "### Memory Bottlenecks", ""]

    total_mem = sum(s.size for s in mem_stats) if mem_stats else 0
    lines.append(f"Total tracked allocations (top entries): {total_mem / (1024**2):.2f} MB")
    lines.append("")

    if mem_stats:
        lines.append("| Rank | Location | Size |")
        lines.append("|------|----------|------|")
        for rank, stat in enumerate(mem_stats[:10], 1):
            size_mb = stat.size / (1024**2)
            size_str = f"{size_mb:.2f} MB" if size_mb >= 0.01 else f"{stat.size / 1024:.1f} KB"
            lines.append(f"| {rank} | `{stat.traceback}` | {size_str} |")
        lines.append("")

    # Theoretical memory for attention
    # Q,K,V: 3 * batch * seq * d * 8 bytes (float64)
    # scores: batch * heads * seq * seq * 8
    # attn_weights: same as scores
    # context: batch * heads * seq * dk * 8
    qkv_bytes = 3 * batch * seq_len * d_model * 8
    score_bytes = batch * 8 * seq_len * seq_len * 8
    theory_mb = (qkv_bytes + 2 * score_bytes) / (1024**2)
    lines.append(f"**Theoretical peak:** ~{theory_mb:.1f} MB "
                 f"(QKV: {qkv_bytes/(1024**2):.1f} MB, "
                 f"scores+weights: {2*score_bytes/(1024**2):.1f} MB)")
    if score_bytes > qkv_bytes:
        lines.append(
            f"  Attention scores dominate memory at O(batch * heads * seq^2). "
            f"For seq_len={seq_len}, this is {score_bytes/(1024**2):.1f} MB per copy."
        )

    # --- Throughput Analysis ---
    lines += ["", "### Throughput Analysis", ""]
    lines.append(f"- Batch size: {batch}")
    lines.append(f"- Avg e2e latency: {avg_e2e:.2f} ms")
    lines.append(f"- Throughput: {throughput:.1f} samples/sec")
    if std_e2e / avg_e2e > 0.1:
        lines.append(
            f"- **Warning:** High variance (CoV={std_e2e/avg_e2e*100:.1f}%). "
            f"NumPy operations may be contending with other processes for CPU cache."
        )

    # FLOPs estimate: 2 matmuls of shape (b*h, seq, dk) @ (b*h, dk, seq) and (b*h, seq, seq) @ (b*h, seq, dk)
    dk = d_model // 8
    flops_score = 2 * batch * 8 * seq_len * dk * seq_len  # matmul Q@K^T
    flops_ctx = 2 * batch * 8 * seq_len * seq_len * dk    # matmul attn@V
    total_flops = flops_score + flops_ctx
    gflops_per_sec = total_flops / (avg_e2e / 1000) / 1e9
    lines.append(f"- Estimated compute: {total_flops / 1e9:.2f} GFLOPs, {gflops_per_sec:.1f} GFLOPS/s")

    # --- Recommendations ---
    lines += ["", "### Recommendations", ""]
    lines.append("1. **Migrate to PyTorch/JAX** and use Flash Attention for 10-100x speedup on GPU.")
    lines.append("2. **Use float32 instead of float64** — NumPy defaults to float64 which halves throughput.")
    if seq_len > 256:
        lines.append(
            f"3. **Reduce sequence length** (currently {seq_len}) or use sparse/linear attention "
            f"to avoid O(seq^2) scaling."
        )
    lines.append("4. **Use np.einsum with optimize=True** for fused multi-contraction computation.")
    lines.append("5. **Consider chunked computation** to reduce peak memory for very long sequences.")

    return "\n".join(lines)


# ============================================================================
# Profiling Configuration
# ============================================================================

NUM_WARMUP = 3
NUM_PROFILED = 5
OUTPUT_DIR = Path("profile_results")
TB_LOG_DIR = OUTPUT_DIR / "tb_logs"


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    batch, seq_len, d_model = 4, 512, 256
    Q = np.random.randn(batch, seq_len, d_model)
    K = np.random.randn(batch, seq_len, d_model)
    V = np.random.randn(batch, seq_len, d_model)

    # Warm-up
    print(f"Running {NUM_WARMUP} warm-up iterations...")
    for _ in range(NUM_WARMUP):
        multi_head_attention(Q, K, V)

    # --- Per-operation timing ---
    print(f"Running {NUM_PROFILED} profiled iterations with per-op timing...")

    def timed_attention(Q, K, V, num_heads=8):
        """Same as multi_head_attention but returns per-op timings."""
        batch, seq_len, d_model = Q.shape
        d_k = d_model // num_heads
        timings = {}

        def split_heads(x):
            return x.reshape(batch, seq_len, num_heads, d_k).transpose(0, 2, 1, 3)

        t0 = time.perf_counter_ns()
        Q_split, K_split, V_split = split_heads(Q), split_heads(K), split_heads(V)
        timings["split_heads"] = (time.perf_counter_ns() - t0) / 1e6

        t0 = time.perf_counter_ns()
        scores = np.matmul(Q_split, K_split.transpose(0, 1, 3, 2)) / np.sqrt(d_k)
        timings["score_matmul"] = (time.perf_counter_ns() - t0) / 1e6

        t0 = time.perf_counter_ns()
        attn_weights = softmax(scores)
        timings["softmax"] = (time.perf_counter_ns() - t0) / 1e6

        t0 = time.perf_counter_ns()
        context = np.matmul(attn_weights, V_split)
        timings["context_matmul"] = (time.perf_counter_ns() - t0) / 1e6

        t0 = time.perf_counter_ns()
        context = context.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)
        timings["reshape"] = (time.perf_counter_ns() - t0) / 1e6

        return context, attn_weights, timings

    all_timings = []
    for _ in range(NUM_PROFILED):
        _, _, t = timed_attention(Q, K, V)
        all_timings.append(t)

    # --- cProfile ---
    print("Running cProfile...")
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(NUM_PROFILED):
        multi_head_attention(Q, K, V)
    profiler.disable()
    profiler.dump_stats(str(OUTPUT_DIR / "cpu_profile.prof"))

    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(20)
    cprofile_text = stream.getvalue()

    # --- tracemalloc ---
    print("Running memory profiling...")
    tracemalloc.start()
    multi_head_attention(Q, K, V)
    snapshot = tracemalloc.take_snapshot()
    tracemalloc.stop()
    mem_stats = snapshot.statistics("lineno")[:15]

    # --- End-to-end timing ---
    e2e = []
    for _ in range(NUM_PROFILED):
        t0 = time.perf_counter_ns()
        multi_head_attention(Q, K, V)
        e2e.append((time.perf_counter_ns() - t0) / 1e6)

    # --- Aggregate per-op timings ---
    avg_timings = {}
    for key in all_timings[0]:
        vals = [t[key] for t in all_timings]
        avg_timings[key] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)

    total = sum(v[0] for v in avg_timings.values())
    op_table = "| Operation | Time (ms) | % |\n|---|---|---|\n"
    for op, (mean, std) in sorted(avg_timings.items(), key=lambda x: -x[1][0]):
        op_table += f"| {op} | {mean:.2f} +/- {std:.2f} | {mean / total * 100:.1f}% |\n"

    mem_table = "\n".join(str(s) for s in mem_stats)
    avg_e2e = statistics.mean(e2e)

    # --- Export metrics to TensorBoard ---
    print("Exporting to TensorBoard...")
    try:
        from torch.utils.tensorboard import SummaryWriter
        _tb_backend = "torch"
    except ImportError:
        try:
            from tensorboardX import SummaryWriter
            _tb_backend = "tensorboardX"
        except ImportError:
            SummaryWriter = None
            _tb_backend = None

    if SummaryWriter is not None:
        TB_LOG_DIR.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(TB_LOG_DIR))

        # Per-iteration e2e latency and throughput
        for i, t in enumerate(e2e):
            writer.add_scalar("profiler/latency_ms", t, i)
            writer.add_scalar("profiler/throughput_samples_per_sec", batch * 1000.0 / t, i)

        # Per-op average timing
        for op, (mean, std) in avg_timings.items():
            writer.add_scalar(f"profiler/ops_avg_ms/{op}", mean, 0)
            writer.add_scalar(f"profiler/ops_pct/{op}", mean / total * 100, 0)

        # Memory summary
        total_mem_kb = sum(s.size for s in mem_stats) / 1024
        writer.add_scalar("profiler/memory_top_allocs_kb", total_mem_kb, 0)

        # Summary scalars
        writer.add_scalar("profiler/avg_latency_ms", avg_e2e, 0)
        writer.add_scalar("profiler/batch_throughput_samples_per_sec",
                          batch * 1000.0 / avg_e2e, 0)

        writer.close()
        print(f"TensorBoard events written to {TB_LOG_DIR} (backend: {_tb_backend})")
    else:
        print("Note: Install tensorboard or tensorboardX for TensorBoard metric export")
        print("  pip install tensorboard   # or: pip install tensorboardX")

    # --- Bottleneck analysis ---
    print("\nAnalyzing bottlenecks...")
    analysis = analyze_bottlenecks(avg_timings, e2e, mem_stats, batch, seq_len, d_model)

    # --- Build summary ---
    report = f"""# Performance Profile: NumPy Multi-Head Attention

## Config
- Shape: batch={batch}, seq_len={seq_len}, d_model={d_model}, heads=8
- Warm-up: {NUM_WARMUP}, Profiled: {NUM_PROFILED}

## End-to-End Timing
- Average: {avg_e2e:.2f} ms
- Throughput: {batch * 1000.0 / avg_e2e:.1f} samples/sec

## Per-Operation Breakdown
{op_table}

## cProfile Top Functions
```
{cprofile_text}
```

## Memory (tracemalloc top allocations)
```
{mem_table}
```

## Bottleneck Analysis
{analysis}

## TensorBoard
- Run `tensorboard --logdir={TB_LOG_DIR}` to view:
  - **SCALARS** tab: per-iteration latency, throughput, per-op timing breakdown
  - Per-op percentage contribution charts

## Next Steps
- Migrate to PyTorch/JAX + Flash Attention for 10-100x GPU speedup
- Use float32 arrays instead of float64 for 2x memory/bandwidth improvement
"""

    (OUTPUT_DIR / "summary.md").write_text(report)
    print(f"\nSummary saved to {OUTPUT_DIR / 'summary.md'}")
    print(f"cProfile stats saved to {OUTPUT_DIR / 'cpu_profile.prof'}")
    if SummaryWriter is not None:
        print(f"TensorBoard: tensorboard --logdir={TB_LOG_DIR}")
    print(f"\nAvg e2e: {avg_e2e:.2f} ms")
    print(f"\nPer-op breakdown:")
    for op, (mean, _) in sorted(avg_timings.items(), key=lambda x: -x[1][0]):
        print(f"  {op:20s}  {mean:8.2f} ms  ({mean / total * 100:.1f}%)")
