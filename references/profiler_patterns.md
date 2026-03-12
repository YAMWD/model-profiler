# Profiler Code Patterns

Detailed instrumentation patterns for each supported framework. Use these as templates when wrapping user models.

## Table of Contents
1. [PyTorch Profiler](#pytorch-profiler)
2. [TensorFlow Profiler](#tensorflow-profiler)
3. [JAX Profiler](#jax-profiler)
4. [ONNX Runtime Profiler](#onnx-runtime-profiler)
5. [General Python (cProfile + tracemalloc)](#general-python)
6. [System-Level (NVIDIA Nsight)](#system-level-nvidia-nsight)
7. [Summary Report Generator](#summary-report-generator)

---

## PyTorch Profiler

### Basic inference profiling

```python
import torch
from torch.profiler import profile, ProfilerActivity, schedule

def profile_pytorch_model(model, input_tensor, num_warmup=3, num_active=5, output_dir="profile_results"):
    """Profile a PyTorch model's inference pass."""
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    model.eval()

    # Warm-up (outside profiler to avoid measuring JIT/lazy init)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_tensor)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Profiled runs
    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
    ) as prof:
        with torch.no_grad():
            for _ in range(num_active):
                _ = model(input_tensor)
                if device.type == "cuda":
                    torch.cuda.synchronize()

    # Export trace
    prof.export_chrome_trace(f"{output_dir}/trace.json")

    # Generate summary
    summary = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)

    return prof, summary
```

### Training step profiling

```python
def profile_pytorch_training(model, dataloader, optimizer, criterion, num_warmup=3, num_active=5, output_dir="profile_results"):
    """Profile a PyTorch training loop."""
    from pathlib import Path
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    device = next(model.parameters()).device
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    model.train()
    data_iter = iter(dataloader)

    # Warm-up
    for _ in range(num_warmup):
        try:
            inputs, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            inputs, targets = next(data_iter)
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Profiled runs
    with profile(
        activities=activities,
        schedule=schedule(wait=0, warmup=0, active=num_active, repeat=1),
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(output_dir),
    ) as prof:
        for step in range(num_active):
            try:
                inputs, targets = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                inputs, targets = next(data_iter)
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            prof.step()

    prof.export_chrome_trace(f"{output_dir}/trace.json")
    summary = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)

    return prof, summary
```

### Memory snapshot (PyTorch 2.1+)

```python
def capture_memory_snapshot(model, input_tensor, output_dir="profile_results"):
    """Capture a detailed CUDA memory snapshot."""
    import pickle
    device = next(model.parameters()).device
    if device.type != "cuda":
        print("Memory snapshots require CUDA device")
        return

    torch.cuda.memory._record_memory_history()
    with torch.no_grad():
        _ = model(input_tensor)
    snapshot = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)

    with open(f"{output_dir}/memory_snapshot.pickle", "wb") as f:
        pickle.dump(snapshot, f)
    # View at: https://pytorch.org/memory_viz
```

---

## TensorFlow Profiler

### Inference profiling

```python
import tensorflow as tf

def profile_tf_model(model, input_data, num_warmup=3, num_active=5, output_dir="profile_results"):
    """Profile a TensorFlow/Keras model."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    logdir = os.path.join(output_dir, "tf_logs")

    # Warm-up
    for _ in range(num_warmup):
        _ = model(input_data)

    # Profiled runs
    tf.profiler.experimental.start(logdir)
    for _ in range(num_active):
        _ = model(input_data)
    tf.profiler.experimental.stop()

    print(f"TensorFlow trace saved to {logdir}")
    print(f"View with: tensorboard --logdir={logdir}")
    return logdir
```

### Keras callback approach (for training)

```python
class ProfilingCallback(tf.keras.callbacks.Callback):
    def __init__(self, logdir, start_step=5, stop_step=10):
        self.logdir = logdir
        self.start_step = start_step
        self.stop_step = stop_step
        self._step = 0

    def on_train_batch_begin(self, batch, logs=None):
        if self._step == self.start_step:
            tf.profiler.experimental.start(self.logdir)
        self._step += 1

    def on_train_batch_end(self, batch, logs=None):
        if self._step == self.stop_step:
            tf.profiler.experimental.stop()
```

---

## JAX Profiler

```python
import jax
import jax.numpy as jnp

def profile_jax_fn(fn, *args, num_warmup=3, num_active=5, output_dir="profile_results"):
    """Profile a JAX function (JIT-compiled or not)."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Compile and warm up
    compiled_fn = jax.jit(fn)
    for _ in range(num_warmup):
        result = compiled_fn(*args)
        result.block_until_ready()

    # Profile
    with jax.profiler.trace(output_dir):
        for _ in range(num_active):
            result = compiled_fn(*args)
            result.block_until_ready()

    print(f"JAX trace saved to {output_dir}")
    print("View with TensorBoard or Perfetto UI")
```

---

## ONNX Runtime Profiler

```python
import onnxruntime as ort

def profile_onnx_model(model_path, input_dict, num_warmup=3, num_active=5, output_dir="profile_results"):
    """Profile an ONNX model using ONNX Runtime's built-in profiler."""
    import os, json
    os.makedirs(output_dir, exist_ok=True)

    sess_options = ort.SessionOptions()
    sess_options.enable_profiling = True
    sess_options.profile_file_prefix = os.path.join(output_dir, "onnx_profile")

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(model_path, sess_options, providers=providers)

    # Warm-up
    for _ in range(num_warmup):
        session.run(None, input_dict)

    # Profiled runs
    for _ in range(num_active):
        session.run(None, input_dict)

    profile_file = session.end_profiling()
    print(f"ONNX Runtime profile: {profile_file}")

    # Parse and summarize
    with open(profile_file) as f:
        profile_data = json.load(f)
    return profile_data
```

---

## General Python

### cProfile + tracemalloc

```python
import cProfile
import tracemalloc
import time

def profile_python_fn(fn, *args, num_runs=5, output_dir="profile_results"):
    """Profile a general Python function with cProfile and memory tracking."""
    import os, pstats, io
    os.makedirs(output_dir, exist_ok=True)

    # CPU profiling
    profiler = cProfile.Profile()
    profiler.enable()
    for _ in range(num_runs):
        result = fn(*args)
    profiler.disable()

    # Save stats
    profiler.dump_stats(f"{output_dir}/cpu_profile.prof")
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats("cumulative")
    stats.print_stats(20)
    cpu_summary = stream.getvalue()

    # Memory profiling
    tracemalloc.start()
    result = fn(*args)
    snapshot = tracemalloc.take_snapshot()
    tracemalloc.stop()

    top_stats = snapshot.statistics("lineno")
    mem_summary = "\n".join(str(s) for s in top_stats[:20])

    # Timing
    times = []
    for _ in range(num_runs):
        start = time.perf_counter_ns()
        fn(*args)
        end = time.perf_counter_ns()
        times.append((end - start) / 1e6)  # ms

    return {
        "cpu_summary": cpu_summary,
        "memory_summary": mem_summary,
        "timing_ms": times,
        "avg_ms": sum(times) / len(times),
    }
```

---

## System-Level (NVIDIA Nsight)

When the user wants deep GPU kernel analysis, suggest running with Nsight Systems:

```bash
# Basic Nsight Systems profiling
nsys profile --trace=cuda,nvtx --output=profile_results/nsys_report python model_script.py

# With NVTX annotations in the Python code:
import torch.cuda.nvtx as nvtx

# Add markers around key sections:
nvtx.range_push("forward_pass")
output = model(input)
nvtx.range_pop()

nvtx.range_push("backward_pass")
loss.backward()
nvtx.range_pop()
```

Provide Nsight instructions as a supplement, not a replacement — the framework-level profiler is the primary tool because it gives op-level semantics.

---

## Summary Report Generator

Use this template function to generate the markdown summary from profiling results:

```python
def generate_summary_report(
    model_name, framework, device_info, timing_data, op_table, memory_data,
    output_path="profile_results/summary.md"
):
    """Generate a human-readable profiling summary report."""
    import statistics

    avg_time = statistics.mean(timing_data)
    std_time = statistics.stdev(timing_data) if len(timing_data) > 1 else 0
    throughput = 1000.0 / avg_time if avg_time > 0 else float('inf')

    report = f"""# Performance Profile: {model_name}
## Hardware: {device_info}
## Framework: {framework}

### Timing Summary
- Average inference time: {avg_time:.2f} ± {std_time:.2f} ms (over {len(timing_data)} runs)
- Throughput: {throughput:.1f} samples/sec

### Top Operations by Time
{op_table}

### Memory Summary
{memory_data}

### Bottleneck Analysis
"""
    # The skill user (Claude) should write the bottleneck analysis based on the
    # actual profiling results, interpreting the numbers and suggesting next steps.

    with open(output_path, "w") as f:
        f.write(report)
    return report
```
