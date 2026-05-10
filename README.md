# Lumina Tensor Core: Python ↔ Metal GPU Bridge 🚀

A high-performance Python extension built in Rust that offloads mathematical computations directly to Apple Silicon GPUs (M1/M2/M3) using the Metal API.

## The Concept
Standard Python relies on the CPU for computations, which becomes a bottleneck for AI and heavy mathematical simulations. Even with multithreading, the GIL gets in the way.
This module completely bypasses the CPU. It takes arrays from Python, allocates them in Unified Memory, and dispatches a Metal Compute Shader to process millions of elements concurrently on the GPU.

## The Architecture
1. **Python**: High-level interface.
2. **PyO3 + Rust**: Safe memory management and bridging.
3. **Metal Crate**: Direct API bindings to macOS GPU drivers.
4. **C++ Metal Shaders**: Native hardware kernels running the math.

## Why this matters?
This is a miniature prototype of the infrastructure powering modern AI frameworks like PyTorch or Apple's MLX. It demonstrates deep low-level systems engineering and GPU compute architecture.

## How to run
```bash
python -m venv venv
source venv/bin/activate
pip install maturin
maturin develop --release
python benchmark.py
```
