"""
RLVR (Reinforcement Learning from Verifiable Rewards) reward model.

Wraps multiple reward functions into a single callable that aggregates
scores across all reward functions for each sample in a batch.
"""

from typing import Callable, List, Optional

import torch


class RLVRRewardModel:
    """
    Reward model that applies verifiable reward functions.

    Aggregates scores from multiple reward functions (e.g., math answer
    verification, format checking) into a single reward tensor.

    Args:
        reward_fn_list: List of reward functions, each taking
            (input_ids, attention_mask, response_start, response_end, gt_answer)
            and returning a scalar reward.
        **kwargs: Additional keyword arguments passed to all reward functions.
    """

    def __init__(self, reward_fn_list: List[Callable], **kwargs) -> None:
        self.reward_fn_list = reward_fn_list
        self.kwargs = kwargs

    def __call__(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        response_start: Optional[List] = None,
        response_end: Optional[List] = None,
        gt_answer: Optional[List] = None,
    ) -> torch.Tensor:
        """
        Compute rewards for a batch of sequences.

        Args:
            input_ids: Token IDs of shape [batch_size, seq_len].
            attention_mask: Attention mask of shape [batch_size, seq_len].
            response_start: List of response start positions per sample.
            response_end: List of response end positions per sample.
            gt_answer: List of ground truth answers per sample.

        Returns:
            Tensor of shape [batch_size] with aggregated reward scores.
        """
        bs = input_ids.size(0)
        rewards = torch.zeros(bs, device=input_ids.device)
        for i in range(bs):
            for reward_fn in self.reward_fn_list:
                rewards[i] += reward_fn(
                    input_ids[i],
                    attention_mask[i],
                    response_start=response_start[i],
                    response_end=response_end[i],
                    gt_answer=gt_answer[i],
                    **self.kwargs,
                )
        return rewards

    def to(self, device: torch.device) -> "RLVRRewardModel":
        """No-op for compatibility with model-based reward models."""
        return self

    def eval(self) -> "RLVRRewardModel":
        """No-op for compatibility with model-based reward models."""
        return self
