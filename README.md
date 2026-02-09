# Distributed GRPO Training

> Scalable reinforcement learning from verifiable rewards using Ray-based producer-consumer architecture with ColossalAI.

## Overview

### What is this?

This workflow implements distributed Group Relative Policy Optimization (GRPO) training for large language models. It uses a producer-consumer architecture where inference workers generate multiple responses per prompt, score them with verifiable reward functions, and training workers update the policy to favor high-quality responses. This enables training models to reason better at math, code generation, and other tasks where correctness can be verified automatically.

### Why use this?

Training LLMs with reinforcement learning traditionally requires a critic model (as in PPO), which doubles memory requirements and adds complexity. GRPO eliminates the critic by computing advantages relative to the group of responses for each prompt. Combined with Ray-based distribution, this approach:

- **Scales across multiple nodes** by separating inference and training onto different GPUs
- **Reduces memory footprint** by removing the need for a critic model
- **Supports verifiable rewards** (math answer checking, code execution) that don't require a learned reward model
- **Supports multiple algorithms**: GRPO, DAPO, REINFORCE++, and RLOO variants

### When to use this?

Use this workflow when:

- You want to improve a language model's reasoning ability on tasks with verifiable answers
- You have access to multi-GPU infrastructure (2+ GPUs minimum)
- Your task domain has clear correctness signals (math, code, structured outputs)
- You want to avoid the overhead of training a separate critic or reward model

**Example use cases:**
- Training a model to solve math problems (GSM8K, competition math)
- Improving code generation accuracy with test-case verification
- Teaching structured chain-of-thought reasoning with format enforcement

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- CUDA-capable GPUs (2+ recommended)
- ColossalAI 0.4+
- Ray 2.9+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-hpcaitech-colossalai-distributed-grpo-training.git
cd workflow-hpcaitech-colossalai-distributed-grpo-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# GRPO training on math reasoning with 2 producers + 2 consumers
python scripts/train.py \
    -m Qwen/Qwen2.5-7B \
    -d config/example_data.jsonl \
    -i 2 -t 2 -g 8

# See all options
python scripts/train.py --help
```

---

## Project Structure

```
workflow-hpcaitech-colossalai-distributed-grpo-training/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml              # Reference configuration with all parameters
│   └── example_data.jsonl        # Example training data (math prompts)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading and collation
│   ├── models/
│   │   ├── __init__.py
│   │   └── reward_model.py       # RLVR reward model wrapper
│   ├── training/
│   │   ├── __init__.py
│   │   └── loss.py               # PolicyLoss (clipped surrogate + KL)
│   ├── distributed/
│   │   ├── __init__.py
│   │   ├── comm.py               # Ray communication primitives
│   │   └── launch.py             # Distributed orchestrator
│   ├── reward/
│   │   ├── __init__.py
│   │   ├── reward_fn.py          # Math, boxed, and code reward functions
│   │   └── verifiable_reward.py  # Batch reward aggregator
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Tensor ops, logging, batch utilities
├── scripts/
│   └── train.py                  # Main training entry point
├── tests/
│   ├── test_utils.py             # Tests for utility functions
│   ├── test_loss.py              # Tests for policy loss
│   └── test_reward.py            # Tests for reward extraction
└── .gitignore
```

**Why this structure?** The codebase follows a standard ML training repository layout, separating concerns into `data` (loading/preprocessing), `models` (reward models), `training` (loss functions), `distributed` (Ray communication and orchestration), and `reward` (verifiable reward computation). The `scripts/` directory provides a single clear entry point, while `config/` documents all tunable parameters.

---

## Configuration

All parameters can be passed as command-line arguments to `scripts/train.py`. The file `config/default.yaml` documents every parameter with its default value.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `-m, --model` | HuggingFace model ID or local path | `Qwen/Qwen2.5-7B` |
| `-d, --dataset` | Training dataset (JSONL format) | `data.jsonl` |
| `-a, --algo` | Algorithm: GRPO, DAPO, REINFORCE_PPB, RLOO | `GRPO` |
| `-i, --num-inferencer` | Number of inference (producer) workers | `2` |
| `-t, --num-trainers` | Number of training (consumer) GPU processes | `2` |
| `-g, --num-generations` | Responses per prompt (group size) | `8` |
| `-lr, --learning-rate` | Learning rate | `1e-6` |
| `-kl, --kl-coeff` | KL divergence penalty coefficient | `0.01` |
| `-rt, --reward-type` | Reward function type | `think_answer_tags` |
| `-b, --backend` | Inference backend: transformers or vllm | `transformers` |
| `-temp, --temperature` | Sampling temperature | `1.0` |
| `-tbs, --train-batch-size` | Unique prompts per training step per DP group | `32` |
| `-tp, --tensor-parallel-size` | Tensor parallel size for consumer | `1` |
| `-zero, --zero-stage` | ZeRO optimization stage | `0` |

### Dataset Format

Training data should be a JSONL file where each line contains:

```json
{"messages": [{"role": "user", "content": "What is 2+3?"}], "gt_answer": "5"}
```

For code tasks:

```json
{"messages": [{"role": "user", "content": "Write a function..."}], "test_cases": "{\"inputs\": [...], \"outputs\": [...]}"}
```

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare your dataset

Create a JSONL file with prompts and ground truth answers. Each line should have a `messages` field (chat format) and either `gt_answer` (math) or `test_cases` (code).

#### 2. Choose your algorithm

| Algorithm | Best for | Key difference |
|-----------|----------|----------------|
| **GRPO** | General use | Standard group-relative advantages with KL penalty |
| **DAPO** | Difficult tasks | Dynamic batching, token-level loss, no KL penalty |
| **REINFORCE_PPB** | Baseline comparison | REINFORCE with per-prompt baseline |
| **RLOO** | Variance reduction | Leave-one-out baseline estimation |

#### 3. Launch training

```bash
# Standard GRPO with math rewards
python scripts/train.py \
    -m Qwen/Qwen2.5-7B \
    -d math_train.jsonl \
    -a GRPO \
    -rt think_answer_tags \
    -i 2 -t 4 -g 8 \
    -lr 1e-6 -kl 0.01

# DAPO variant with vLLM for faster inference
python scripts/train.py \
    -m Qwen/Qwen2.5-7B \
    -d math_train.jsonl \
    -a DAPO \
    -b vllm \
    -i 2 -t 4 -g 16

# Code generation with test verification
python scripts/train.py \
    -m Qwen/Qwen2.5-7B \
    -d code_train.jsonl \
    -rt code \
    -cv http://localhost:8000/check_correctness
```

#### 4. Multi-node training

```bash
# Start Ray head node
ray start --head --port=6379

# Start worker nodes
ray start --address=<head-ip>:6379

# Launch training with master address
python scripts/train.py \
    -m Qwen/Qwen2.5-7B \
    -d data.jsonl \
    --master_address <head-ip> \
    -i 4 -t 8
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `-tp N` | Enable tensor parallelism with N GPUs per consumer |
| `-pp N` | Enable pipeline parallelism with N stages |
| `-zero {0,1,2}` | ZeRO optimization stage |
| `-nb N` | Buffer N producer batches before training starts (reduces bubble time) |
| `-si N` | Save checkpoint every N steps |
| `-ei N` | Evaluate every N steps |
| `--enable_profiling` | Enable CUDA profiling |

---

## Development

### Running Tests

```bash
PYTHONPATH=. pytest tests/ -v
```

### Architecture Overview

The system uses a **producer-consumer** pattern coordinated by Ray:

1. **Producers** (inference workers) generate multiple responses per prompt using the current policy
2. **Reward functions** score each response (math verification, code execution, format checking)
3. **Group-relative advantages** are computed by normalizing rewards within each prompt group
4. **Consumers** (training workers) update the policy using clipped importance-sampling gradients
5. **Weight synchronization** broadcasts updated weights back to producers via Ray object store

```
┌──────────────┐     ┌──────────────┐
│  Producer 0  │     │  Producer 1  │   (Inference)
│  Generate    │     │  Generate    │
│  + Reward    │     │  + Reward    │
└──────┬───────┘     └──────┬───────┘
       │    Experience       │
       └──────────┬──────────┘
                  ▼
       ┌──────────────────┐
       │  SharedVariable   │   (Ray Actor)
       │  Actor (Queue)    │
       └────────┬─────────┘
                │
       ┌────────┴─────────┐
       ▼                   ▼
┌──────────────┐   ┌──────────────┐
│  Consumer 0  │   │  Consumer 1  │   (Training)
│  GRPO Loss   │   │  GRPO Loss   │
│  + Update    │   │  + Update    │
└──────┬───────┘   └──────┬───────┘
       │    Updated Weights │
       └──────────┬────────┘
                  ▼
         Back to Producers
```

---

## References

- [ColossalAI Repository](https://github.com/hpcaitech/ColossalAI) - Source distributed training framework
- [GRPO Paper](https://arxiv.org/abs/2402.03300) - Group Relative Policy Optimization
- [ColossalChat Distributed RL](https://github.com/hpcaitech/ColossalAI/tree/main/applications/ColossalChat/coati/distributed) - Reference implementation

---

## License

This project is based on code from ColossalAI, licensed under the Apache License 2.0.
