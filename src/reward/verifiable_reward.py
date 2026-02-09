"""
Verifiable reward wrapper for batch reward computation.

Aggregates multiple reward functions (math verification, code execution, etc.)
and applies them to batches of generated responses, returning reward triplets
of (reward_score, format_accuracy, answer_accuracy).
"""

import inspect
from typing import Any, Callable, Dict, List, Optional

import torch


class VerifiableReward:
    """
    Batch-level verifiable reward aggregator.

    Wraps one or more reward functions and applies them to each sample
    in a batch, returning stacked reward triplets.

    Args:
        reward_fns: List of reward functions to apply.
        **kwargs: Additional keyword arguments forwarded to each reward function
            (e.g., tokenizer, max_new_tokens, response_format_tags).
    """

    def __init__(self, reward_fns: List[Callable], **kwargs: Any) -> None:
        self.reward_fns = reward_fns
        self.kwargs = kwargs

    def __call__(
        self,
        input_ids: torch.LongTensor,
        gt_answer: Optional[List[str]] = None,
        test_cases: Optional[List[str]] = None,
        response_idx: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Compute rewards for a batch of generated responses.

        Args:
            input_ids: Token IDs including prompt + response [B, S].
            gt_answer: Ground truth answers per sample (for math tasks).
            test_cases: Test cases per sample (for code tasks).
            response_idx: Start/end indices of the response region per sample.

        Returns:
            Tensor of shape [B, 3] with (reward, format_acc, answer_acc) per sample.
        """
        bs = input_ids.size(0)
        rewards = torch.zeros((bs, 3), device=input_ids.device)

        for reward_fn in self.reward_fns:
            fn_args = inspect.getfullargspec(reward_fn).args
            if "gt_answer" in fn_args:
                reward_batch = torch.stack(
                    [
                        reward_fn(
                            input_ids[i],
                            gt_answer=gt_answer[i],
                            response_idx=response_idx[i],
                            **self.kwargs,
                        )
                        for i in range(bs)
                    ],
                    dim=0,
                )
            elif "test_cases" in fn_args:
                reward_batch = torch.stack(
                    [
                        reward_fn(
                            input_ids[i],
                            test_cases=test_cases[i],
                            response_idx=response_idx[i],
                            **self.kwargs,
                        )
                        for i in range(bs)
                    ],
                    dim=0,
                )
            else:
                reward_batch = torch.stack(
                    [
                        reward_fn(
                            input_ids[i],
                            response_idx=response_idx[i],
                            **self.kwargs,
                        )
                        for i in range(bs)
                    ],
                    dim=0,
                )

            rewards += reward_batch
        return rewards
