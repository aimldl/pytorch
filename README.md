# PyTorch
* Homepage: [PyTorch Official Website](https://pytorch.org/)

PyTorch is an open-source deep learning framework designed for flexible and high-performance machine learning research and production. It provides tensor computation (similar to NumPy) with strong GPU acceleration, and deep neural network capabilities built on an automatic differentiation (Autograd) system.

Originally developed by Meta (Facebook AI Research), PyTorch is now governed by the PyTorch Foundation under the Linux Foundation, making it a vendor-neutral, community-driven open-source project. [1](https://legalclarity.org/who-owns-pytorch-meta-the-linux-foundation-or-both/)

PyTorch is widely used in both academia and industry, and has become one of the dominant frameworks for modern deep learning workloads.

```bash
$ python -c "import torch; print(torch.__version__)"
2.12.0
$
```
---
## 🚀 Recommended Flow

This repository is designed as a **learning + execution system**.

Follow this order:

1. SETUP.md
2. ROADMAP.md
3. Start with:
   - `docs/01-basics/01-tensors.ipynb`
4. For each step:
   - Study → then immediately implement:
   - `projects/01-tensors/`

------

## 🧭 Repository Structure

```
env/        → Environment setup (optional reference)
docs/       → Step-by-step learning materials (main path)
projects/   → Hands-on implementations (must-do)
systems/    → Advanced system/infra topics (reference)
prompts/    → LLM prompt templates (automation)
```

------

## 🔥 How to Use This Repo (Important)

> ❌ Do NOT just read docs
>  ✅ Always pair docs with projects

### ✅ Correct usage pattern

```
docs/01-basics/01-tensors.ipynb
    ↓
projects/01-tensors/
```

Repeat this pattern throughout the repo.

------

## 📚 Learning Path Overview

### Step 1. Core PyTorch

- [ ] tensors
- [ ] autograd
- [ ] nn.Module
- [ ] training loop

### Step 2. Model Building

- [ ] CNN
- [ ] RNN
- [ ] Transformer

### Step 3. Modern PyTorch (2.x)

- [ ] torch.compile
- [ ] AMP
- [ ] performance optimization

### Step 4. Large Scale Systems

- [ ] distributed training (DDP)
- [ ] multi-node training
- [ ] Slurm / cluster execution

### Step 5. LLM Systems

- [ ] tokenization
- [ ] pretraining / finetuning
- [ ] serving: vLLM, Triton
- [ ] end-to-end pipeline

------

## ⚠️ Design Principles

This repo follows these rules:

- Simple > complex
- Flow > completeness
- Execution > theory
- Separation of concerns:
  - docs ≠ projects ≠ systems

------

## PyTorch Core Components

- `torch`: Tensor library
- `torch.nn`: Neural networks
- `torch.autograd`: Automatic differentiation
- `torch.optim`: Optimization
- `torch.utils.data`: Data loading

------

## Key Features (PyTorch 2.x)

### 1. Python-first and Dynamic Execution
- Eager execution (imperative programming) remains the default.
- Highly intuitive and flexible for research and experimentation.

### 2. torch.compile
- Introduced in PyTorch 2.0, `torch.compile()` is the main optimization API.
- It compiles models using backend compilers (e.g., TorchInductor + Triton) to significantly accelerate training and inference.

### 3. Autograd (Automatic Differentiation)
- Tape-based dynamic computation graph.
- Enables efficient backpropagation with minimal code.

### 4. GPU / Accelerator Support
- Native CUDA support (NVIDIA GPUs), plus AMD ROCm and other accelerators.
- Expanded support for modern hardware and distributed training.

### 5. Production-Ready Ecosystem
- TorchScript and TorchServe enable easier deployment.
- Seamless transition from research to production environments.

### 6. Distributed Training
- Scalable distributed training via `torch.distributed`.
- Supports large-scale model training across multiple machines.

---
## PyTorch Core Components

- `torch`: Tensor library (NumPy-like, GPU-accelerated)
- `torch.nn`: Neural network layers and models
- `torch.autograd`: Automatic differentiation engine
- `torch.optim`: Optimization algorithms
- `torch.utils.data`: Data loading utilities

## PyTorch Domain Libraries
PyTorch provides domain-specific libraries to accelerate development.

### Actively Maintained
- **torchvision**: Computer vision datasets, models, and transforms
- **torchaudio**: Audio processing and speech models

### Additional Ecosystem Libraries
- **torchdata**: Data pipeline utilities
- **torchrec / torchrl / torchserve / torchx**: Specialized domain and production tools

### Status Change
- **torchtext**: ⚠️ Development has been deprecated and stopped (final stable release ~2024).
  - Users are encouraged to move to alternatives such as Hugging Face ecosystem or TorchData.
---

## Evolution Since PyTorch 1.x (e.g., 1.4.0)
- Introduction of **PyTorch 2.x compiler stack (`torch.compile`)**
- Much stronger **performance optimization (kernel fusion, graph execution)**
- Improved **distributed training and large-scale model support**
- Transition to **modern Python (>= 3.10) and newer CUDA toolchains**
- Shift from a company-led project to a **foundation-governed open ecosystem**
