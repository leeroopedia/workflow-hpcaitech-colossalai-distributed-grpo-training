#!/usr/bin/env python3
"""
Distributed GRPO Training Entry Point.

Launches Ray-based distributed GRPO training with producer-consumer architecture
for reinforcement learning from verifiable rewards.

Usage:
    # Basic GRPO training on math tasks
    python scripts/train.py -m Qwen/Qwen2.5-7B -d data.jsonl

    # DAPO variant with vLLM backend
    python scripts/train.py -m Qwen/Qwen2.5-7B -d data.jsonl -a DAPO -b vllm

    # Multi-GPU with custom parallelism
    python scripts/train.py -m Qwen/Qwen2.5-7B -d data.jsonl \\
        -t 4 -i 2 -g 8 -tp 2 --zero-stage 2

    # Code generation tasks
    python scripts/train.py -m Qwen/Qwen2.5-7B -d code_data.jsonl \\
        -rt code -cv http://localhost:8000/check_correctness

    python scripts/train.py --help
"""

import argparse
import json
import logging
import os
from pathlib import Path

import ray
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Default system prompts per reward type
DEFAULT_SYSTEM_PROMPTS = {
    "think_answer_tags": (
        "You are a helpful assistant. The assistant first thinks about the reasoning "
        "process in the mind and then provides the user with the answer. The reasoning "
        "process and answer are enclosed within <think> </think> and <answer> </answer> "
        "tags, respectively, i.e., <think> reasoning process here </think>"
        "<answer> answer here </answer>. Now the user asks you to solve a math problem "
        "that involves reasoning. After thinking, when you finally reach a conclusion, "
        "clearly output the final answer without explanation within the <answer> </answer> "
        "tags, i.e., <answer> 123 </answer>.\n\n"
    ),
    "boxed": "Please reason step by step, and put your final answer within \\boxed{}.",
    "code": "You are a helpful assistant.",
}

# Bypass proxy for local addresses
os.environ["no_proxy"] = "127.0.0.1,localhost"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model and data
    parser.add_argument("-m", "--model", type=str, default="Qwen/Qwen2.5-7B",
                        help="Model path or HuggingFace model ID.")
    parser.add_argument("-cp", "--checkpoint-path", type=str, default=None,
                        help="Path to checkpoint to resume from.")
    parser.add_argument("-d", "--dataset", type=str, default="data.jsonl",
                        help="Path to training dataset (JSONL format).")
    parser.add_argument("-ed", "--eval-dataset", type=str, default=None,
                        help='Eval datasets as JSON: {"task1":"path1.jsonl","task2":"path2.jsonl"}')
    parser.add_argument("-p", "--project", type=str, default="GRPO",
                        help="Project name for W&B logging.")
    parser.add_argument("-e", "--num-episodes", type=int, default=1,
                        help="Number of training episodes.")

    # Distributed training
    parser.add_argument("-t", "--num-trainers", type=int, default=2,
                        help="Number of training (consumer) GPU processes.")
    parser.add_argument("-i", "--num-inferencer", type=int, default=2,
                        help="Number of inference (producer) workers.")
    parser.add_argument("-g", "--num-generations", type=int, default=8,
                        help="Number of responses generated per prompt (GRPO group size).")
    parser.add_argument("-ibs", "--inference-batch-size", type=int, default=64,
                        help="Prompts per inference step. Must be divisible by tbs.")
    parser.add_argument("-imbs", "--inference-microbatch-size", type=int, default=8,
                        help="Effective batch size for generation.")
    parser.add_argument("-tbs", "--train-batch-size", type=int, default=32,
                        help="Unique prompts per training step per DP group.")
    parser.add_argument("-tMbs", "--train-minibatch-size", type=int, default=8,
                        help="Unique prompts per mini-batch per DP group.")
    parser.add_argument("-tmbs", "--train-microbatch-size", type=int, default=2,
                        help="Effective batch size per DP group for forward/backward.")
    parser.add_argument("-tp", "--tensor-parallel-size", type=int, default=1,
                        help="Tensor parallel size for consumer.")
    parser.add_argument("-pp", "--pipeline-parallel-size", type=int, default=1,
                        help="Pipeline parallel size for consumer.")
    parser.add_argument("-zero", "--zero-stage", type=int, default=0,
                        help="ZeRO optimization stage (0, 1, or 2).")
    parser.add_argument("--ray_dir", type=str, default=None,
                        help="Custom temp directory for Ray cluster data.")
    parser.add_argument("--master_address", type=str, default=None,
                        help="Master address for multi-node training.")
    parser.add_argument("--master_port", type=int, default=29506,
                        help="Master port for multi-node training.")

    # Sampling parameters
    parser.add_argument("-b", "--backend", type=str, default="transformers",
                        choices=["transformers", "vllm"],
                        help="Inference backend.")
    parser.add_argument("-temp", "--temperature", type=float, default=1.0,
                        help="Sampling temperature.")
    parser.add_argument("-topk", "--top-k", type=int, default=None,
                        help="Top-k for sampling.")
    parser.add_argument("-topp", "--top-p", type=float, default=1.0,
                        help="Top-p (nucleus) sampling threshold.")
    parser.add_argument("-s", "--system-prompt", type=str, default=None,
                        help="System prompt for conversations.")
    parser.add_argument("-mnt", "--max-new-tokens", type=int, default=3584,
                        help="Max new tokens for generation.")
    parser.add_argument("-mpt", "--max-prompt-tokens", type=int, default=512,
                        help="Max prompt tokens.")
    parser.add_argument("-ptp", "--producer-tensor-parallel-size", type=int, default=1,
                        help="Tensor parallel size for producer.")

    # GRPO parameters
    parser.add_argument("-a", "--algo", type=str, default="GRPO",
                        choices=["DAPO", "GRPO", "REINFORCE_PPB", "RLOO"],
                        help="RL algorithm variant.")
    parser.add_argument("-lr", "--learning-rate", type=float, default=1e-6,
                        help="Learning rate.")
    parser.add_argument("-kl", "--kl-coeff", type=float, default=0.01,
                        help="KL penalty coefficient.")
    parser.add_argument("-rt", "--reward-type", type=str, default="think_answer_tags",
                        choices=["think_answer_tags", "boxed", "code"],
                        help="Reward type for GRPO.")
    parser.add_argument("-cv", "--code-verifier-api-url", type=str, default=None,
                        help="API URL for code verification server.")
    parser.add_argument("-ei", "--eval-interval", type=int, default=-1,
                        help="Evaluation interval in training steps.")
    parser.add_argument("-nb", "--n-behind", type=int, default=0,
                        help="Producer batches to buffer before training starts.")

    # Logging/Checkpointing
    parser.add_argument("-si", "--save-interval", type=int, default=100,
                        help="Checkpoint save interval in steps.")
    parser.add_argument("-sd", "--save-dir", type=str, default="./model",
                        help="Directory for saving checkpoints.")
    parser.add_argument("-esd", "--eval-save-dir", type=str, default="./eval",
                        help="Directory for saving evaluation results.")
    parser.add_argument("-rsd", "--rollout-save-dir", type=str, default="./rollouts",
                        help="Directory for saving rollout logs.")
    parser.add_argument("--enable_profiling", action="store_true", default=False,
                        help="Enable CUDA profiling.")

    return parser.parse_args()


def build_grpo_config(args: argparse.Namespace) -> dict:
    """Build algorithm-specific GRPO configuration."""
    response_format_tags = None
    if args.reward_type == "think_answer_tags":
        response_format_tags = {
            "think_start": {"text": "<think>", "num_occur": 1},
            "think_end": {"text": "</think>", "num_occur": 1},
            "answer_start": {"text": "<answer>", "num_occur": 1},
            "answer_end": {"text": "</answer>", "num_occur": 1},
        }

    base = {
        "algo": args.algo,
        "lr": args.learning_rate,
        "train_microbatch_size": args.train_microbatch_size,
        "beta": args.kl_coeff,
        "loss_variation": "sample_level",
        "reward_fn_type": args.reward_type,
        "max_length": args.max_new_tokens + args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "response_format_tags": response_format_tags,
    }

    if args.algo == "DAPO":
        base.update({
            "filter_range": [0.01, 0.99],
            "dynamic_batching": True,
            "clip_eps_low": 0.2,
            "clip_eps_high": 0.28,
            "skip_threshold": 20.0,
            "beta": 0,
            "loss_variation": "token_level",
            "soft_over_length_punishment": True,
            "cache_length": min(1024, int(args.max_new_tokens / 4)),
            "filter_truncated_response": True,
        })

    if args.reward_type == "code":
        assert args.code_verifier_api_url is not None, (
            "Please provide a code verifier API URL for code reward type."
        )
        base["code_verifier_api_url"] = args.code_verifier_api_url

    return base


def main() -> None:
    args = parse_args()

    if args.train_minibatch_size is None:
        args.train_minibatch_size = args.train_batch_size
    if args.inference_batch_size is None:
        args.inference_batch_size = args.train_batch_size

    assert (
        args.train_minibatch_size * args.num_generations >= args.train_microbatch_size
        and args.train_microbatch_size > 0
    ), "Train micro batch size must be > 0 and <= train mini batch size * num generations"
    assert (
        args.train_minibatch_size <= args.train_batch_size
        and args.train_batch_size % args.train_minibatch_size == 0
    ), "Train batch size must be divisible by train mini batch size"

    # Initialize Ray cluster
    logger.info("Initializing Ray cluster...")
    if args.master_address is None:
        ray.init(
            address="local",
            namespace="grpo-training",
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "false"}},
        )
    else:
        ray.init(
            _node_ip_address=args.master_address,
            namespace="grpo-training",
            _temp_dir=args.ray_dir,
            runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "false"}},
        )

    if args.top_k is None:
        args.top_k = 50 if args.backend == "transformers" else -1

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Build configs
    inference_model_config = dict(path=args.model, checkpoint_path=args.checkpoint_path)
    train_model_config = dict(
        path=args.model,
        use_flash_attention_2=True,
        use_cache=False,
        checkpoint_path=args.checkpoint_path,
    )
    generate_config = dict(top_k=args.top_k, top_p=args.top_p, temperature=args.temperature)
    grpo_config = build_grpo_config(args)

    if args.backend == "transformers":
        inference_model_config.update(dict(use_flash_attention_2=True, torch_dtype=torch.bfloat16))
        generate_config.update(dict(
            max_length=args.max_new_tokens + args.max_prompt_tokens,
            do_sample=True,
            max_new_tokens=None,
            early_stopping=args.reward_type != "think_answer_tags",
            stop_strings=["</answer>"] if args.reward_type == "think_answer_tags" else None,
        ))
    elif args.backend == "vllm":
        inference_model_config.update(dict(
            gpu_memory_utilization=0.7,
            enforce_eager=True,
            enable_chunked_prefill=True,
            max_model_len=args.max_new_tokens + args.max_prompt_tokens,
            tensor_parallel_size=args.producer_tensor_parallel_size,
        ))
        generate_config.update(dict(
            max_tokens=args.max_new_tokens,
            ignore_eos=args.reward_type == "think_answer_tags",
            include_stop_str_in_output=True,
            stop=["</answer>"] if args.reward_type == "think_answer_tags" else None,
        ))

    eval_generation_config = {"temperature": 0.6}

    if args.system_prompt is None:
        args.system_prompt = DEFAULT_SYSTEM_PROMPTS[args.reward_type]

    logger.info("Starting distributed GRPO training...")
    logger.info("  Algorithm: %s", args.algo)
    logger.info("  Model: %s", args.model)
    logger.info("  Backend: %s", args.backend)
    logger.info("  Producers: %d, Consumers: %d", args.num_inferencer, args.num_trainers)
    logger.info("  Generations per prompt: %d", args.num_generations)

    # Import and launch
    from src.distributed.launch import launch_distributed

    launch_distributed(
        num_producers=args.num_inferencer,
        num_proc_per_producer=inference_model_config.get(
            "tensor_parallel_size", args.producer_tensor_parallel_size
        ),
        num_consumer_procs=args.num_trainers,
        num_episodes=args.num_episodes,
        inference_batch_size=args.inference_batch_size,
        inference_microbatch_size=args.inference_microbatch_size,
        train_batch_size=args.train_batch_size,
        train_minibatch_size=args.train_minibatch_size,
        train_dataset_config={
            "path": args.dataset,
            "max_length": args.max_prompt_tokens,
            "system_prompt": args.system_prompt,
        },
        inference_model_config=inference_model_config,
        generate_config=generate_config,
        num_generations=args.num_generations,
        train_model_config=train_model_config,
        grpo_config=grpo_config,
        plugin_config={
            "tp_size": args.tensor_parallel_size,
            "pp_size": args.pipeline_parallel_size,
            "microbatch_size": max(1, args.train_microbatch_size // args.pipeline_parallel_size),
            "zero_stage": args.zero_stage,
            "max_norm": 1.0,
        },
        inference_backend=args.backend,
        master_addr="localhost",
        master_port=args.master_port,
        core_algo=args.algo,
        project_name=args.project,
        save_interval=args.save_interval,
        save_dir=os.path.join(args.save_dir, args.project.replace(" ", "_")),
        eval_dataset_config=(
            {
                k: {"path": v, "max_length": args.max_prompt_tokens, "system_prompt": args.system_prompt}
                for k, v in json.loads(args.eval_dataset).items()
            }
            if args.eval_dataset
            else None
        ),
        eval_interval=args.eval_interval,
        eval_save_dir=os.path.join(args.eval_save_dir, args.project.replace(" ", "_")),
        eval_generation_config=eval_generation_config,
        log_rollout_interval=20,
        rollout_save_dir=args.rollout_save_dir,
        enable_profiling=args.enable_profiling,
        n_behind=args.n_behind,
    )

    logger.info("Training completed successfully!")


if __name__ == "__main__":
    main()
