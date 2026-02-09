"""
Utility functions for distributed GRPO training.

Provides batch manipulation, tensor computation, logging, and
communication helper functions used throughout the training pipeline.
"""

import json
import os
from typing import Any, Dict, List

import torch


def unbind_batch(batch: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
    """
    Unbind a batched dictionary of tensors into a list of single-sample dicts.

    Args:
        batch: Dict mapping keys to tensors with batch dimension 0.

    Returns:
        List of dicts, one per sample in the batch.
    """
    batches: List[Dict[str, torch.Tensor]] = []
    for k, v in batch.items():
        if len(batches) == 0:
            unbinded_tensors = v.unbind(0)
            batches = [{k: tensor} for tensor in unbinded_tensors]
        else:
            unbinded_tensors = v.unbind(0)
            assert len(batches) == len(unbinded_tensors)
            for i, tensor in enumerate(unbinded_tensors):
                batches[i][k] = tensor
    return batches


def bind_batch(batches: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Stack a list of single-sample dicts into a batched dictionary.

    Args:
        batches: List of dicts, each mapping keys to tensors.

    Returns:
        Dict with stacked tensors along dimension 0.
    """
    batch: Dict[str, torch.Tensor] = {}
    for k in batches[0].keys():
        batch[k] = torch.stack([b[k] for b in batches], dim=0)
    return batch


def pre_send(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Compress masks to bool dtype before sending over the network.

    Args:
        batch: Batch dict potentially containing attention_mask and action_mask.

    Returns:
        Batch with masks compressed to torch.bool.
    """
    if "attention_mask" in batch:
        batch["attention_mask"] = batch["attention_mask"].to(torch.bool)
    if "action_mask" in batch:
        batch["action_mask"] = batch["action_mask"].to(torch.bool)
    return batch


def post_recv(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Decompress masks from bool back to int dtype after receiving.

    Args:
        batch: Batch dict with bool-typed masks.

    Returns:
        Batch with masks as torch.int.
    """
    if "attention_mask" in batch:
        batch["attention_mask"] = batch["attention_mask"].to(torch.int)
    if "action_mask" in batch:
        batch["action_mask"] = batch["action_mask"].to(torch.int)
    return batch


def update_by_default(data: Dict[str, Any], default: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge default values into a config dict without overwriting existing keys.

    Args:
        data: User-provided configuration.
        default: Default values to fill in.

    Returns:
        Merged configuration dict.
    """
    data = data.copy()
    for k, v in default.items():
        if k not in data:
            data[k] = v
    return data


def log_probs_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    Compute log probabilities from logits for the given label tokens.

    Args:
        logits: Model output logits [B, T, V].
        labels: Target token IDs [B, T].

    Returns:
        Log probabilities for each label token [B, T].
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    per_label_logps = log_probs.gather(dim=-1, index=labels.unsqueeze(-1))
    return per_label_logps.squeeze(-1)


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """
    Compute entropy from logits.

    Uses the numerically stable formula: H = logsumexp(x) - sum(softmax(x) * x).

    Args:
        logits: Unnormalized log probabilities [*, V].

    Returns:
        Entropy values [*].
    """
    p = torch.nn.functional.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(p * logits, dim=-1)
    return entropy


def masked_mean(
    tensor: torch.Tensor, mask: torch.Tensor, dim: int = 1
) -> torch.Tensor:
    """
    Compute masked mean along a dimension.

    Args:
        tensor: Input tensor.
        mask: Binary mask of the same shape.
        dim: Dimension to reduce.

    Returns:
        Mean of masked elements.
    """
    tensor = tensor * mask
    tensor = tensor.sum(dim=dim)
    mask_sum = mask.sum(dim=dim)
    mean = tensor / (mask_sum + 1e-8)
    return mean


def masked_sum(
    tensor: torch.Tensor, mask: torch.Tensor, dim: int = 1
) -> torch.Tensor:
    """
    Compute masked sum along a dimension.

    Args:
        tensor: Input tensor.
        mask: Binary mask of the same shape.
        dim: Dimension to reduce.

    Returns:
        Sum of masked elements.
    """
    tensor = tensor * mask
    return tensor.sum(dim=dim)


def safe_append_to_jsonl_file(file_path: str, data: List[Dict]) -> None:
    """
    Thread-safe append of records to a JSONL file using file locking.

    Args:
        file_path: Path to the JSONL output file.
        data: List of dicts to serialize as JSON lines.
    """
    try:
        from filelock import FileLock
    except ImportError:
        raise ImportError("filelock is required: pip install filelock")

    with FileLock(file_path + ".lock"):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "a", encoding="utf8") as f:
            for entry in data:
                json_line = json.dumps(entry, ensure_ascii=False)
                f.write(json_line + "\n")
