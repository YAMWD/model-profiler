# model-profiler

A Claude skill that automatically instruments Python AI/ML models with profiling code for hardware performance analysis.

Hand it any model — PyTorch, TensorFlow/Keras, JAX, ONNX Runtime, or plain NumPy — and it produces a runnable profiling script that generates TensorBoard events and summary reports.

## What It Does

Given your model code, the skill will:

1. **Detect the framework** (PyTorch, TF/Keras, JAX, ONNX, NumPy)
2. **Choose the right profiler** (`torch.profiler`, `tf.profiler`, `jax.profiler.trace`, `cProfile`, etc.)
3. **Wrap your model** — original logic stays untouched
4. **Generate a script** that outputs:
   - `profile_results/tb_logs/` — TensorBoard event files (view with `tensorboard --logdir=profile_results/tb_logs`)
   - `profile_results/summary.md` — human-readable report with timing, memory, and bottleneck analysis

## Installation

### As a Claude Code skill

```bash
# Copy into your Claude Code skills directory
cp -r model-profiler ~/.claude/skills/
```

### As a Cowork / Claude Desktop skill

Package and install:

```bash
cd model-profiler
zip -r ../model-profiler.skill SKILL.md references/ examples/
```

Then open the `.skill` file in Claude Desktop to install.

## Usage

Once installed, just ask Claude to profile your model:

> "Profile this PyTorch model for me"

> "Why is my model slow? Here's the code..."

> "I need to benchmark this on GPU, can you instrument it?"

The skill triggers on keywords like: *profile*, *benchmark*, *latency*, *throughput*, *memory usage*, *FLOPS*, *bottleneck*, *trace*, *performance analysis*.

## Examples

Three runnable examples are included in `examples/`:

```bash
# PyTorch ResNet-18 (requires torch, torchvision)
python examples/pytorch_resnet.py

# TensorFlow/Keras text classifier (requires tensorflow)
python examples/keras_text_classifier.py

# Plain NumPy attention (no framework dependencies)
python examples/numpy_attention.py
```

Each writes results to `profile_results/` in the current directory.

## Output Format

Every profiled script produces:

| File | Description |
|------|-------------|
| `profile_results/tb_logs/` | TensorBoard event files — view with `tensorboard --logdir=profile_results/tb_logs` |
| `profile_results/summary.md` | Markdown report: timing stats, top ops, memory, bottleneck analysis |
| `profile_results/tf_logs/` | *(TensorFlow only)* TensorBoard-compatible logs |
| `profile_results/cpu_profile.prof` | *(Python/NumPy only)* cProfile stats, loadable with `pstats` or `snakeviz` |

## Project Structure

```
model-profiler/
├── SKILL.md                          # Skill definition (instructions for Claude)
├── README.md                         # This file
├── references/
│   └── profiler_patterns.md          # Code templates for each framework
└── examples/
    ├── pytorch_resnet.py             # PyTorch example
    ├── keras_text_classifier.py      # TensorFlow/Keras example
    └── numpy_attention.py            # NumPy example
```

## Supported Frameworks & Profilers

| Framework | Profiler | GPU | CPU | Memory |
|-----------|----------|-----|-----|--------|
| PyTorch | `torch.profiler` | CUDA activity tracing | CPU ops + FLOPS | `profile_memory=True` |
| TensorFlow/Keras | `tf.profiler` | TensorBoard trace | TensorBoard trace | Built-in |
| JAX | `jax.profiler.trace` | XLA trace | XLA trace | Via trace |
| ONNX Runtime | Built-in profiling | CUDA EP | CPU EP | Via profiler |
| NumPy / Python | `cProfile` + `tracemalloc` | N/A | Function-level | Allocation tracking |

For deep GPU kernel analysis, the skill also suggests NVIDIA Nsight Systems (`nsys`) as a complement to framework-level profiling.

## License

MIT
