"""Tests for policy loss computation."""

import torch

from src.training.loss import PolicyLoss


def test_policy_loss_basic():
    loss_fn = PolicyLoss(clip_eps_low=0.2, clip_eps_high=0.2, beta=0.01)
    batch_size, seq_len = 4, 10

    log_probs = torch.randn(batch_size, seq_len)
    old_log_probs = log_probs.detach() + torch.randn_like(log_probs) * 0.1
    advantages = torch.randn(batch_size, 1).expand(-1, seq_len)
    per_token_kl = torch.abs(torch.randn(batch_size, seq_len))
    action_mask = torch.ones(batch_size, seq_len)

    loss, max_ratio = loss_fn(log_probs, old_log_probs, advantages, per_token_kl, action_mask)
    assert loss.dim() == 0  # scalar
    assert max_ratio.dim() == 0


def test_policy_loss_no_kl():
    loss_fn = PolicyLoss(beta=0.0)
    batch_size, seq_len = 2, 5

    log_probs = torch.zeros(batch_size, seq_len)
    old_log_probs = torch.zeros(batch_size, seq_len)
    advantages = torch.ones(batch_size, seq_len)
    per_token_kl = torch.ones(batch_size, seq_len) * 100  # should be ignored

    loss, _ = loss_fn(log_probs, old_log_probs, advantages, per_token_kl)
    # With ratio=1 and advantages=1, loss = -min(1, 1) = -1
    assert abs(loss.item() - (-1.0)) < 1e-5


def test_policy_loss_token_level():
    loss_fn = PolicyLoss(loss_variation="token_level", beta=0.0)
    batch_size, seq_len = 2, 5

    log_probs = torch.zeros(batch_size, seq_len)
    old_log_probs = torch.zeros(batch_size, seq_len)
    advantages = torch.ones(batch_size, seq_len)
    per_token_kl = torch.zeros(batch_size, seq_len)
    action_mask = torch.ones(batch_size, seq_len)
    total_tokens = torch.tensor(float(batch_size * seq_len))

    loss, _ = loss_fn(
        log_probs, old_log_probs, advantages, per_token_kl,
        action_mask=action_mask,
        total_effective_tokens_in_batch=total_tokens,
    )
    assert loss.dim() == 0
