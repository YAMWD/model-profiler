"""
Example: Profile a plain-NumPy multi-head attention implementation.

Usage:
    python examples/numpy_attention.py

Demonstrates profiling vanilla Python/NumPy code with cProfile and
tracemalloc (no deep-learning framework required).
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
# Profiling Configuration
# ============================================================================

NUM_WARMUP = 3
NUM_PROFILED = 5
OUTPUT_DIR = Path("profile_results")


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

    # --- Build summary ---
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
Softmax dominates because it computes {batch * 8 * seq_len} independent
softmax vectors, each over {seq_len} elements, requiring exp() and two
reductions. NumPy doesn't fuse these — each is a separate C call with
Python overhead.

For production, migrate to PyTorch/JAX and use Flash Attention for
10-100x speedup on GPU.
"""

    (OUTPUT_DIR / "summary.md").write_text(report)
    print(f"\nSummary saved to {OUTPUT_DIR / 'summary.md'}")
    print(f"cProfile stats saved to {OUTPUT_DIR / 'cpu_profile.prof'}")
    print(f"\nAvg e2e: {avg_e2e:.2f} ms")
    print(f"\nPer-op breakdown:")
    for op, (mean, _) in sorted(avg_timings.items(), key=lambda x: -x[1][0]):
        print(f"  {op:20s}  {mean:8.2f} ms  ({mean / total * 100:.1f}%)")
