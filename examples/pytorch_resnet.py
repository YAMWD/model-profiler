"""
Example: Profile a PyTorch ResNet-18 image classifier.

Usage:
    python examples/pytorch_resnet.py

This demonstrates how the model-profiler skill instruments a PyTorch model.
It wraps the original model with torch.profiler, runs warm-up + profiled
iterations, exports TensorBoard events via tensorboard_trace_handler,
and produces a bottleneck analysis report covering latency, memory, and throughput.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torch.profiler import profile, ProfilerActivity, schedule
import torch.profiler
import statistics
import time
from pathlib import Path

# ============================================================================
# Original Model (unchanged)
# ============================================================================

class ImageClassifier(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.backbone(x)


# ============================================================================
# Bottleneck Analyzer
# ============================================================================

def analyze_bottlenecks(prof, timing, batch_size, device):
    """Parse profiling data and return a structured bottleneck analysis."""
    key_avgs = prof.key_averages()
    avg_ms = statistics.mean(timing)
    std_ms = statistics.stdev(timing) if len(timing) > 1 else 0.0
    throughput = batch_size * 1000.0 / avg_ms if avg_ms > 0 else float("inf")

    # --- Latency Analysis ---
    sorted_by_cpu = sorted(key_avgs, key=lambda e: -e.self_cpu_time_total)
    total_cpu_us = sum(e.self_cpu_time_total for e in key_avgs) or 1
    latency_lines = ["### Latency Bottlenecks", ""]
    latency_lines.append(f"Total profiled CPU time: {total_cpu_us / 1e3:.1f} ms")
    latency_lines.append(f"Wall-clock avg per iteration: {avg_ms:.2f} +/- {std_ms:.2f} ms")
    latency_lines.append("")
    latency_lines.append("| Rank | Operation | Self CPU (ms) | % of Total | Calls |")
    latency_lines.append("|------|-----------|---------------|------------|-------|")
    cumulative_pct = 0.0
    dominant_op = None
    for rank, ev in enumerate(sorted_by_cpu[:10], 1):
        pct = ev.self_cpu_time_total / total_cpu_us * 100
        if rank == 1:
            dominant_op = (ev.key, pct)
        cumulative_pct += pct
        latency_lines.append(
            f"| {rank} | `{ev.key}` | {ev.self_cpu_time_total / 1e3:.2f} | {pct:.1f}% | {ev.count} |"
        )
    latency_lines.append("")
    if dominant_op and dominant_op[1] > 50:
        latency_lines.append(
            f"**Finding:** `{dominant_op[0]}` dominates at {dominant_op[1]:.1f}% of CPU time. "
            f"This single operation is the primary latency bottleneck."
        )
    elif dominant_op:
        latency_lines.append(
            f"**Finding:** Top operation `{dominant_op[0]}` accounts for {dominant_op[1]:.1f}% "
            f"of CPU time. Latency is spread across multiple operations."
        )

    # --- Memory Analysis ---
    memory_lines = ["", "### Memory Bottlenecks", ""]
    sorted_by_mem = sorted(
        key_avgs, key=lambda e: -abs(getattr(e, "self_cpu_memory_usage", 0) or 0)
    )
    total_self_mem = sum(abs(getattr(e, "self_cpu_memory_usage", 0) or 0) for e in key_avgs)
    if total_self_mem > 0:
        memory_lines.append("| Rank | Operation | Self Memory | Calls |")
        memory_lines.append("|------|-----------|-------------|-------|")
        for rank, ev in enumerate(sorted_by_mem[:10], 1):
            mem = getattr(ev, "self_cpu_memory_usage", 0) or 0
            if abs(mem) < 1024:
                continue
            mem_str = f"{mem / (1024**2):.2f} MB" if abs(mem) > 1024**2 else f"{mem / 1024:.1f} KB"
            memory_lines.append(f"| {rank} | `{ev.key}` | {mem_str} | {ev.count} |")
        memory_lines.append("")
        peak_ev = sorted_by_mem[0] if sorted_by_mem else None
        if peak_ev:
            peak_mem = getattr(peak_ev, "self_cpu_memory_usage", 0) or 0
            memory_lines.append(
                f"**Finding:** Largest memory consumer is `{peak_ev.key}` "
                f"at {peak_mem / (1024**2):.1f} MB per call."
            )
    else:
        memory_lines.append("No significant memory allocation data captured.")

    if device.type == "cuda":
        cuda_alloc = torch.cuda.max_memory_allocated() / (1024**3)
        cuda_reserved = torch.cuda.max_memory_reserved() / (1024**3)
        memory_lines.append("")
        memory_lines.append(f"- CUDA peak allocated: {cuda_alloc:.2f} GB")
        memory_lines.append(f"- CUDA peak reserved: {cuda_reserved:.2f} GB")
        frag = (cuda_reserved - cuda_alloc) / cuda_reserved * 100 if cuda_reserved > 0 else 0
        if frag > 20:
            memory_lines.append(
                f"- **Warning:** {frag:.0f}% memory fragmentation (reserved >> allocated). "
                f"Consider using a memory pool or reducing allocation churn."
            )

    # --- Throughput Analysis ---
    throughput_lines = ["", "### Throughput Analysis", ""]
    throughput_lines.append(f"- Batch size: {batch_size}")
    throughput_lines.append(f"- Avg latency: {avg_ms:.2f} ms/batch")
    throughput_lines.append(f"- Throughput: {throughput:.1f} samples/sec")
    throughput_lines.append(f"- Variance: {std_ms:.2f} ms (CoV: {std_ms / avg_ms * 100:.1f}%)")
    if std_ms / avg_ms > 0.1:
        throughput_lines.append(
            "- **Warning:** High latency variance (>10% CoV) suggests system interference "
            "or non-deterministic scheduling. Pin CPU cores or increase batch size."
        )

    total_flops = sum(getattr(e, "flops", 0) or 0 for e in key_avgs)
    if total_flops > 0:
        gflops_per_sec = total_flops / (avg_ms / 1000) / 1e9
        throughput_lines.append(f"- Compute: {total_flops / 1e9:.2f} GFLOPs/iteration, {gflops_per_sec:.1f} GFLOPS/s")

    # --- Recommendations ---
    rec_lines = ["", "### Recommendations", ""]
    if dominant_op and "conv" in dominant_op[0].lower():
        rec_lines.append("1. **Convolution-bound:** Consider using `torch.backends.cudnn.benchmark = True` "
                         "or switching to a GPU for massive speedup on convolutions.")
    if dominant_op and dominant_op[1] > 70:
        rec_lines.append(f"1. **Single-op dominated:** `{dominant_op[0]}` takes {dominant_op[1]:.0f}% of time. "
                         "Focus optimization here for maximum impact.")
    if device.type == "cpu":
        rec_lines.append("2. **CPU-only run:** Move to GPU with `.cuda()` for typically 10-50x speedup on this model.")
    rec_lines.append("3. **Increase batch size** to improve GPU utilization and amortize per-batch overhead.")
    rec_lines.append("4. **Try `torch.compile()`** (PyTorch 2.0+) for automatic kernel fusion.")
    rec_lines.append("5. **Use mixed precision** (`torch.autocast`) to halve memory bandwidth and boost throughput.")

    return "\n".join(latency_lines + memory_lines + throughput_lines + rec_lines)


# ============================================================================
# Profiling Configuration
# ============================================================================

NUM_WARMUP = 3
NUM_PROFILED = 5
BATCH_SIZE = 8
OUTPUT_DIR = Path("profile_results")
TB_LOG_DIR = OUTPUT_DIR / "tb_logs"


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = ImageClassifier(num_classes=10)
    dummy_input = torch.randn(BATCH_SIZE, 3, 224, 224)

    device = next(model.parameters()).device
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    model.eval()

    # Warm-up
    print(f"Running {NUM_WARMUP} warm-up iterations...")
    with torch.no_grad():
        for _ in range(NUM_WARMUP):
            model(dummy_input)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Profile with TensorBoard event export
    print(f"Running {NUM_PROFILED} profiled iterations...")
    print(f"TensorBoard logs will be written to {TB_LOG_DIR}")
    timing = []
    with profile(
        activities=activities,
        schedule=schedule(wait=0, warmup=0, active=NUM_PROFILED, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(TB_LOG_DIR)),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        with torch.no_grad():
            for _ in range(NUM_PROFILED):
                t0 = time.perf_counter_ns()
                model(dummy_input)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                timing.append((time.perf_counter_ns() - t0) / 1e6)
                prof.step()

    # Also export Chrome trace for Perfetto
    prof.export_chrome_trace(str(OUTPUT_DIR / "trace.json"))

    # Log scalar metrics to TensorBoard
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(TB_LOG_DIR))
        for i, t in enumerate(timing):
            writer.add_scalar("profiler/latency_ms", t, i)
            writer.add_scalar("profiler/throughput_samples_per_sec", BATCH_SIZE * 1000.0 / t, i)
        writer.add_scalar("profiler/avg_latency_ms", statistics.mean(timing), 0)
        writer.add_scalar("profiler/std_latency_ms",
                          statistics.stdev(timing) if len(timing) > 1 else 0.0, 0)

        key_avgs = prof.key_averages()
        for ev in sorted(key_avgs, key=lambda e: -e.self_cpu_time_total)[:15]:
            tag = ev.key.replace("/", "_")
            writer.add_scalar(f"profiler/ops_self_cpu_us/{tag}", ev.self_cpu_time_total, 0)

        writer.close()
        print(f"TensorBoard scalars written to {TB_LOG_DIR}")
    except ImportError:
        print("Note: Install tensorboard (`pip install tensorboard`) for scalar metric logging")

    # Run bottleneck analysis
    print("\nAnalyzing bottlenecks...")
    analysis = analyze_bottlenecks(prof, timing, BATCH_SIZE, device)

    # Summary report
    avg_ms = statistics.mean(timing)
    std_ms = statistics.stdev(timing) if len(timing) > 1 else 0.0
    op_table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)

    report = f"""# Performance Profile: ResNet-18 ImageClassifier

## Config
- Device: {device}
- Input: batch={BATCH_SIZE}, 3x224x224
- Warm-up: {NUM_WARMUP}, Profiled: {NUM_PROFILED}

## Timing
- Average: {avg_ms:.2f} +/- {std_ms:.2f} ms
- Throughput: {BATCH_SIZE * 1000.0 / avg_ms:.1f} samples/sec

## Top Operations
```
{op_table}
```

## Bottleneck Analysis
{analysis}

## TensorBoard
- Run `tensorboard --logdir={TB_LOG_DIR}` to view:
  - **SCALARS** tab: per-iteration latency, throughput, per-op CPU time
  - **PYTORCH_PROFILER** tab: op-level timeline, GPU kernel view, memory curve
- Also: open `trace.json` in https://ui.perfetto.dev/ for Chrome trace timeline

## Next Steps
- For GPU profiling add `.cuda()` and re-run
- Use `nsys profile python examples/pytorch_resnet.py` for kernel-level detail
"""
    (OUTPUT_DIR / "summary.md").write_text(report)
    print(f"\nTrace saved to {OUTPUT_DIR / 'trace.json'}")
    print(f"Summary saved to {OUTPUT_DIR / 'summary.md'}")
    print(f"TensorBoard: tensorboard --logdir={TB_LOG_DIR}")
    print(f"\nAvg inference: {avg_ms:.2f} ms ({BATCH_SIZE * 1000.0 / avg_ms:.1f} samples/sec)")
