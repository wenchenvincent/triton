# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

Triton is a language and compiler for writing highly efficient custom Deep-Learning primitives. It provides a Python-based DSL that compiles to highly optimized GPU code through an MLIR-based compiler infrastructure.

## Core Build Commands

### Initial Setup
```bash
# Install build dependencies
pip install -r python/requirements.txt
pip install -r python/test-requirements.txt

# Build and install Triton (editable installation)
pip install -e . --no-build-isolation

# Or use the convenient make command
make dev-install
```

### Building with Custom LLVM
```bash
# Build with custom LLVM from source (if needed)
make dev-install-llvm

# Or manually with environment variables:
export LLVM_BUILD_DIR=$HOME/llvm-project/build
LLVM_INCLUDE_DIRS=$LLVM_BUILD_DIR/include \
  LLVM_LIBRARY_DIR=$LLVM_BUILD_DIR/lib \
  LLVM_SYSPATH=$LLVM_BUILD_DIR \
  pip install -e .
```

### Build Optimization Tips
- Use `TRITON_BUILD_WITH_CLANG_LLD=true` for faster builds with lld linker
- Use `TRITON_BUILD_WITH_CCACHE=true` to enable ccache
- Set `MAX_JOBS=<n>` to limit parallel jobs if running out of memory
- Pass `--no-build-isolation` to pip for faster incremental builds

## Testing Commands

### Run All Tests
```bash
# Full test suite (requires GPU)
make test

# Tests without GPU
make test-nogpu
```

### Run Specific Test Categories
```bash
# Unit tests
make test-unit

# Regression tests
make test-regression

# MLIR lit tests
make test-lit

# C++ unit tests
make test-cpp

# Interpreter tests
make test-interpret

# Profiler tests
make test-proton

# Gluon tests
make test-gluon
```

### Run Individual Tests
```bash
# Run specific test file
python -m pytest python/test/unit/language/test_core.py

# Run with specific test function
python -m pytest python/test/unit/language/test_core.py::test_function_name

# Run with verbose output
python -m pytest -vvv python/test/unit/language/test_core.py

# Run tests in parallel (N processes)
python -m pytest -n 8 python/test/unit/
```

## Architecture Overview

### Compilation Pipeline
The Triton compiler follows this high-level flow:
1. **Python AST** → Triton IR (TTIR) - Frontend parsing and initial IR generation
2. **TTIR** → Triton GPU IR (TTGIR) - GPU-specific transformations and optimizations
3. **TTGIR** → Backend-specific IR - Target-specific lowering (NVIDIA/AMD)
4. **Backend IR** → LLVM IR → PTX/AMDGCN - Final code generation

### Key Directories

- **python/triton/**: Main Python package
  - `compiler/`: Compiler infrastructure and AST→IR conversion
  - `language/`: Triton language primitives and core operations
  - `runtime/`: JIT compilation, caching, and kernel launching
  - `backends/`: Backend-specific code generation

- **lib/**: C++ MLIR implementations
  - `Dialect/`: MLIR dialect definitions (Triton, TritonGPU, TritonNvidiaGPU)
  - `Conversion/`: MLIR conversion passes between dialects
  - `Analysis/`: Analysis passes (alias analysis, allocation, etc.)
  - `Target/`: Backend code generation (PTX, AMDGCN)

- **include/triton/**: C++ headers and TableGen definitions
  - Contains MLIR dialect definitions (*.td files)
  - Pass definitions and interfaces

- **third_party/**: Backend-specific implementations
  - `nvidia/`: NVIDIA-specific passes and optimizations
  - `amd/`: AMD ROCm backend
  - `proton/`: Profiling infrastructure

- **test/**: Testing infrastructure
  - MLIR lit tests organized by dialect
  - Unit tests for C++ components

## Debugging and Development

### Environment Variables for Debugging

```bash
# Dump IR before every MLIR pass
MLIR_ENABLE_DUMP=1 python your_script.py

# Dump only for specific kernel
MLIR_ENABLE_DUMP=kernel_name python your_script.py

# Dump LLVM IR before every pass
LLVM_IR_ENABLE_DUMP=1 python your_script.py

# Use Triton interpreter (allows Python breakpoints in kernels)
TRITON_INTERPRET=1 python your_script.py

# Generate MLIR reproducer on failure
TRITON_REPRODUCER_PATH=reproducer.mlir python your_script.py

# Force recompilation (bypass cache)
TRITON_ALWAYS_COMPILE=1 python your_script.py

# Print autotuning results
TRITON_PRINT_AUTOTUNING=1 python your_script.py

# Enable timing information
MLIR_ENABLE_TIMING=1 python your_script.py
LLVM_ENABLE_TIMING=1 python your_script.py

# Dump kernel IR and PTX/AMDGCN
TRITON_KERNEL_DUMP=1 python your_script.py
TRITON_DUMP_DIR=/path/to/dump python your_script.py
```

### Cache Management
Triton caches compiled kernels in `~/.triton/cache/`. Clear with:
```bash
rm -rf ~/.triton/cache/*
```

Set custom cache location:
```bash
export TRITON_HOME=/custom/path
```

## Key Concepts

### JIT Compilation
Triton kernels are JIT-compiled using the `@triton.jit` decorator. The compilation happens on first call with specific argument types and is cached for reuse.

### Autotuning
Triton supports autotuning through the `@triton.autotune` decorator with multiple configs. The best configuration is selected based on benchmarking.

### Constexpr
Parameters marked with `tl.constexpr` are compile-time constants and trigger recompilation when changed.

### Program IDs and Grid
Triton kernels operate on a grid of program instances. Each program has a unique ID accessible via `tl.program_id(axis)`.

## Common Development Tasks

### Adding a New Pass
1. Define the pass in appropriate `include/triton/*/Passes.td`
2. Implement in `lib/*/YourPass.cpp`
3. Add to the pipeline in the backend's `add_stages` method
4. Write lit tests in `test/*/your-pass.mlir`

### Debugging a Compilation Issue
1. Use `MLIR_ENABLE_DUMP=1` to see IR at each stage
2. Identify the failing pass from the dump
3. Use `TRITON_REPRODUCER_PATH` to generate a minimal reproducer
4. Run `triton-opt` with the reproducer for faster iteration

### Running a Single Kernel
```python
import triton
import triton.language as tl

@triton.jit
def kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # ... kernel logic
    tl.store(y_ptr + offsets, x, mask=mask)
```

## Backend Support
- **NVIDIA GPUs**: Compute Capability 8.0+ (primary backend)
- **AMD GPUs**: ROCm 6.2+ (active development)
- **CPUs**: Under development (out-of-tree)
- **Intel XPU**: Available as out-of-tree module