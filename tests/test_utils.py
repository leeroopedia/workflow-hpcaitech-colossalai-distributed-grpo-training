"""Tests for utility functions."""

import torch

from src.utils.helpers import (
    bind_batch,
    log_probs_from_logits,
    masked_mean,
    masked_sum,
    post_recv,
    pre_send,
    unbind_batch,
    entropy_from_logits,
)


def test_unbind_and_bind_batch():
    batch = {
        "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
        "mask": torch.tensor([[1, 1, 0], [1, 1, 1]]),
    }
    unbinded = unbind_batch(batch)
    assert len(unbinded) == 2
    assert torch.equal(unbinded[0]["input_ids"], torch.tensor([1, 2, 3]))
    assert torch.equal(unbinded[1]["mask"], torch.tensor([1, 1, 1]))

    rebound = bind_batch(unbinded)
    assert torch.equal(rebound["input_ids"], batch["input_ids"])
    assert torch.equal(rebound["mask"], batch["mask"])


def test_pre_send_post_recv():
    batch = {
        "attention_mask": torch.tensor([[1, 1, 0]], dtype=torch.int),
        "action_mask": torch.tensor([[1, 0, 1]], dtype=torch.int),
        "input_ids": torch.tensor([[10, 20, 30]]),
    }
    compressed = pre_send(batch)
    assert compressed["attention_mask"].dtype == torch.bool
    assert compressed["action_mask"].dtype == torch.bool

    restored = post_recv(compressed)
    assert restored["attention_mask"].dtype == torch.int
    assert torch.equal(restored["attention_mask"], torch.tensor([[1, 1, 0]]))


def test_log_probs_from_logits():
    logits = torch.randn(2, 3, 10)  # [B, T, V]
    labels = torch.randint(0, 10, (2, 3))
    log_probs = log_probs_from_logits(logits, labels)
    assert log_probs.shape == (2, 3)
    assert (log_probs <= 0).all()


def test_masked_mean():
    tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.float)
    result = masked_mean(tensor, mask)
    assert result.shape == (2,)
    assert abs(result[0].item() - 1.5) < 1e-5
    assert abs(result[1].item() - 5.0) < 1e-5


def test_masked_sum():
    tensor = torch.tensor([[1.0, 2.0, 3.0]])
    mask = torch.tensor([[1, 0, 1]], dtype=torch.float)
    result = masked_sum(tensor, mask)
    assert abs(result.item() - 4.0) < 1e-5


def test_entropy_from_logits():
    logits = torch.zeros(2, 10)  # Uniform distribution
    entropy = entropy_from_logits(logits)
    assert entropy.shape == (2,)
    # Entropy of uniform over 10 = ln(10) ≈ 2.302
    assert abs(entropy[0].item() - 2.302585) < 0.01
