"""
Example: Profile a PyTorch ResNet-18 image classifier.

Usage:
    python examples/pytorch_resnet.py

This demonstrates how the model-profiler skill instruments a PyTorch model.
It wraps the original model with torch.profiler, runs warm-up + profiled
iterations, and outputs a Chrome trace + markdown summary report.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torch.profiler import profile, ProfilerActivity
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

    model = ImageClassifier(num_classes=10)
    dummy_input = torch.randn(8, 3, 224, 224)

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

    # Profile
    print(f"Running {NUM_PROFILED} profiled iterations...")
    timing = []
    with profile(
        activities=activities,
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

    # Export trace
    prof.export_chrome_trace(str(OUTPUT_DIR / "trace.json"))
    print(f"Trace saved to {OUTPUT_DIR / 'trace.json'}")

    # Summary report
    avg_ms = statistics.mean(timing)
    std_ms = statistics.stdev(timing) if len(timing) > 1 else 0.0
    op_table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15)

    report = f"""# Performance Profile: ResNet-18 ImageClassifier

## Config
- Device: {device}
- Input: batch=8, 3x224x224
- Warm-up: {NUM_WARMUP}, Profiled: {NUM_PROFILED}

## Timing
- Average: {avg_ms:.2f} +/- {std_ms:.2f} ms
- Throughput: {1000.0 / avg_ms:.1f} batches/sec

## Top Operations
```
{op_table}
```

## Next Steps
- Open trace.json in https://ui.perfetto.dev/ for a timeline view
- For GPU profiling add `.cuda()` and re-run
- Use `nsys profile python examples/pytorch_resnet.py` for kernel-level detail
"""
    (OUTPUT_DIR / "summary.md").write_text(report)
    print(f"Summary saved to {OUTPUT_DIR / 'summary.md'}")
    print(f"\nAvg inference: {avg_ms:.2f} ms ({1000.0 / avg_ms:.1f} batches/sec)")
