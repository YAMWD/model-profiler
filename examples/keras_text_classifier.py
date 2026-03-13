"""
Example: Profile a TensorFlow/Keras text classifier.

Usage:
    python examples/keras_text_classifier.py

Demonstrates profiling a Keras Sequential model with tf.profiler.
Exports TensorBoard-compatible trace logs with scalar event summaries
(latency, throughput, memory) and produces a bottleneck analysis report.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow import keras
import numpy as np
import time
import statistics

# ============================================================================
# Original Model (unchanged)
# ============================================================================

def build_text_classifier(vocab_size=10000, max_length=200, num_classes=5):
    model = keras.Sequential([
        keras.layers.Embedding(vocab_size, 128, input_length=max_length),
        keras.layers.Bidirectional(keras.layers.LSTM(64, return_sequences=True)),
        keras.layers.Bidirectional(keras.layers.LSTM(32)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ============================================================================
# Bottleneck Analyzer
# ============================================================================

def analyze_bottlenecks(timing, batch_size, model):
    """Analyze profiling data and return a structured bottleneck report."""
    avg_ms = statistics.mean(timing)
    std_ms = statistics.stdev(timing) if len(timing) > 1 else 0.0
    throughput = batch_size * 1000.0 / avg_ms if avg_ms > 0 else float("inf")

    # --- Latency Analysis ---
    lines = ["### Latency Bottlenecks", ""]
    lines.append(f"Wall-clock avg per iteration: {avg_ms:.2f} +/- {std_ms:.2f} ms")
    lines.append("")

    # Identify layer types and their parameter counts as proxy for cost
    layer_info = []
    total_params = 0
    for layer in model.layers:
        params = layer.count_params()
        total_params += params
        layer_info.append((layer.name, layer.__class__.__name__, params))

    lines.append("| Layer | Type | Parameters | % of Params |")
    lines.append("|-------|------|------------|-------------|")
    for name, ltype, params in layer_info:
        pct = params / total_params * 100 if total_params > 0 else 0
        if params > 0:
            lines.append(f"| `{name}` | {ltype} | {params:,} | {pct:.1f}% |")
    lines.append("")

    # Detect LSTM/RNN bottleneck
    rnn_layers = [l for l in model.layers
                  if any(rtype in l.__class__.__name__.lower()
                         for rtype in ("lstm", "gru", "rnn", "bidirectional"))]
    rnn_params = sum(l.count_params() for l in rnn_layers)

    if rnn_params > total_params * 0.3:
        lines.append(
            f"**Finding:** Recurrent layers account for {rnn_params:,} params "
            f"({rnn_params / total_params * 100:.0f}% of model). "
            f"LSTMs/GRUs process tokens sequentially and cannot parallelize across time steps, "
            f"making them the dominant latency bottleneck."
        )

    # --- Memory Analysis ---
    lines += ["", "### Memory Bottlenecks", ""]
    # Estimate memory from parameter count (float32 = 4 bytes)
    param_mem_mb = total_params * 4 / (1024**2)
    lines.append(f"- Estimated parameter memory: {param_mem_mb:.1f} MB (float32)")

    # Check for embedding layer memory
    embed_layers = [l for l in model.layers if "embedding" in l.__class__.__name__.lower()]
    if embed_layers:
        for l in embed_layers:
            embed_params = l.count_params()
            embed_mb = embed_params * 4 / (1024**2)
            lines.append(f"- Embedding layer `{l.name}`: {embed_mb:.1f} MB ({embed_params:,} params)")
            if embed_mb > param_mem_mb * 0.3:
                lines.append(
                    f"  **Finding:** Embedding consumes {embed_mb / param_mem_mb * 100:.0f}% of parameter memory. "
                    f"Consider reducing vocab or embedding dim, or using quantized embeddings."
                )

    # Activation memory estimate (rough: batch * seq_len * hidden * num_layers * 4 bytes)
    if rnn_layers:
        lines.append("")
        lines.append(
            "- **RNN activation memory** scales as O(batch * seq_len * hidden_dim) per layer. "
            "Bidirectional layers double this. For long sequences, this can exceed parameter memory."
        )

    # --- Throughput Analysis ---
    lines += ["", "### Throughput Analysis", ""]
    lines.append(f"- Batch size: {batch_size}")
    lines.append(f"- Avg latency: {avg_ms:.2f} ms/batch")
    lines.append(f"- Throughput: {throughput:.1f} samples/sec")
    if std_ms / avg_ms > 0.1:
        lines.append(
            f"- **Warning:** High variance ({std_ms:.2f} ms, CoV={std_ms/avg_ms*100:.1f}%) "
            f"may indicate TF graph retracing or GC pauses."
        )

    # --- Recommendations ---
    lines += ["", "### Recommendations", ""]
    if rnn_layers:
        lines.append(
            "1. **Replace LSTMs with Conv1D + GlobalMaxPooling** for 2-5x inference speedup "
            "without significant accuracy loss on classification tasks."
        )
        lines.append(
            "2. **Use Transformer-based encoder** (self-attention) for better parallelism "
            "and often higher accuracy."
        )
    lines.append(f"3. **Increase batch size** (current: {batch_size}) to amortize per-sample overhead.")
    lines.append("4. **Enable XLA compilation:** `tf.function(jit_compile=True)` for kernel fusion.")
    lines.append("5. **Use mixed precision:** `tf.keras.mixed_precision.set_global_policy('mixed_float16')` "
                 "to halve memory bandwidth on GPU.")
    lines.append("6. **Quantize for deployment:** TFLite int8 quantization for mobile/edge inference.")

    return "\n".join(lines)


# ============================================================================
# Profiling Configuration
# ============================================================================

NUM_WARMUP = 3
NUM_PROFILED = 5
BATCH_SIZE = 16
OUTPUT_DIR = "profile_results"
LOGDIR = os.path.join(OUTPUT_DIR, "tf_logs")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model = build_text_classifier()
    dummy_input = np.random.randint(0, 10000, size=(BATCH_SIZE, 200))

    model.summary()

    # Warm-up
    print(f"\nRunning {NUM_WARMUP} warm-up iterations...")
    for _ in range(NUM_WARMUP):
        model(dummy_input, training=False)

    # Profile with tf.profiler (TensorBoard-native)
    print(f"Running {NUM_PROFILED} profiled iterations...")
    timing = []

    tf.profiler.experimental.start(LOGDIR)
    for i in range(NUM_PROFILED):
        t0 = time.perf_counter_ns()
        model(dummy_input, training=False)
        timing.append((time.perf_counter_ns() - t0) / 1e6)
    tf.profiler.experimental.stop()

    print(f"TensorFlow trace saved to {LOGDIR}")

    # Log scalar metrics as TensorBoard events
    writer = tf.summary.create_file_writer(LOGDIR)
    with writer.as_default():
        for i, t in enumerate(timing):
            tf.summary.scalar("profiler/latency_ms", t, step=i)
            tf.summary.scalar("profiler/throughput_samples_per_sec",
                              BATCH_SIZE * 1000.0 / t, step=i)
        avg_ms = statistics.mean(timing)
        std_ms = statistics.stdev(timing) if len(timing) > 1 else 0.0
        tf.summary.scalar("profiler/avg_latency_ms", avg_ms, step=0)
        tf.summary.scalar("profiler/std_latency_ms", std_ms, step=0)
        tf.summary.scalar("profiler/batch_throughput_samples_per_sec",
                          BATCH_SIZE * 1000.0 / avg_ms, step=0)
    writer.flush()
    print(f"TensorBoard scalar events written to {LOGDIR}")

    # Bottleneck analysis
    print("\nAnalyzing bottlenecks...")
    analysis = analyze_bottlenecks(timing, BATCH_SIZE, model)

    # Summary
    report = f"""# Performance Profile: Keras Text Classifier

## Config
- Input: batch={BATCH_SIZE}, seq_len=200, vocab=10000
- Warm-up: {NUM_WARMUP}, Profiled: {NUM_PROFILED}

## Timing
- Average: {avg_ms:.2f} +/- {std_ms:.2f} ms
- Throughput: {BATCH_SIZE * 1000.0 / avg_ms:.1f} samples/sec

## Bottleneck Analysis
{analysis}

## TensorBoard
- Run `tensorboard --logdir={LOGDIR}` to view:
  - **PROFILE** tab: op-level timeline, TF graph execution, memory breakdown
  - **SCALARS** tab: per-iteration latency and throughput curves

## Next Steps
- Try replacing LSTMs with Conv1D + GlobalMaxPooling for 2-5x speedup
- Batch size 32+ amortizes per-sample overhead significantly
"""
    with open(os.path.join(OUTPUT_DIR, "summary.md"), "w") as f:
        f.write(report)
    print(f"Summary saved to {OUTPUT_DIR}/summary.md")
    print(f"\nTensorBoard: tensorboard --logdir={LOGDIR}")
    print(f"Avg inference: {avg_ms:.2f} ms ({BATCH_SIZE * 1000.0 / avg_ms:.1f} samples/sec)")
