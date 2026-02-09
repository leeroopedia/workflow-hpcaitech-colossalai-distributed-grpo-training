"""
Reward functions for verifiable tasks.

Provides three reward functions for different task types:
- math_reward_fn: Math reasoning with think/answer tags
- boxed_math_reward_fn: Math reasoning with \\boxed{} format
- code_reward_fn: Code generation with test-case execution

Each function returns a tensor of [reward, format_accuracy, answer_accuracy].
"""

import json
import re
from typing import Dict, Optional, Tuple

import torch


# Result codes for math verification
CANNOT_PARSE_GT_ANSWER = -1
CANNOT_PARSE_PREDICTION = -2
SUCCESS = 1
MATCHING_FAIL = 0


def extract_solution(text: str) -> Tuple[Optional[str], str]:
    """
    Extract the final answer from a response with <think>/<answer> tags.

    Args:
        text: Model response text.

    Returns:
        Tuple of (extracted_answer or None, processed_text).
    """
    processed = text.strip()
    answer_match = re.search(r"<answer>(.*?)</answer>", processed, re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip(), processed
    return None, processed


def extract_boxed_solution(text: str) -> Optional[str]:
    """
    Extract answer from \\boxed{...} format.

    Args:
        text: Model response text.

    Returns:
        Content inside \\boxed{} or None if not found.
    """
    match = re.search(r"\\boxed\{(.*?)\}", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def validate_response_structure(text: str, tags: Optional[Dict]) -> bool:
    """
    Validate that a response contains required format tags with correct counts.

    Args:
        text: Model response text.
        tags: Dict mapping tag names to {"text": str, "num_occur": int}.

    Returns:
        True if all tags appear the expected number of times.
    """
    if not tags:
        return True
    for tag_name in tags:
        expected_text = tags[tag_name]["text"]
        expected_count = tags[tag_name]["num_occur"]
        if text.count(expected_text) != expected_count:
            return False
    return True


def verify_math_answer(
    completion: str, gt_answer: str
) -> int:
    """
    Verify if a completion matches the ground truth using symbolic math comparison.

    Falls back to exact string matching if math_verify is not available.

    Args:
        completion: Model's parsed answer.
        gt_answer: Ground truth answer string.

    Returns:
        SUCCESS (1), MATCHING_FAIL (0), or negative error codes.
    """
    try:
        from latex2sympy2_extended import NormalizationConfig
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        if not completion.startswith("\\boxed{"):
            completion = "\\boxed{" + completion + "}"
        if not gt_answer.startswith("\\boxed{"):
            gt_answer = "\\boxed{" + gt_answer + "}"

        target = (
            ExprExtractionConfig(),
            LatexExtractionConfig(
                normalization_config=NormalizationConfig(
                    nits=False,
                    malformed_operators=False,
                    basic_latex=True,
                    boxed="all",
                    units=True,
                ),
                boxed_match_priority=0,
            ),
        )

        parsed_gt = parse(gt_answer, extraction_config=target)
        if len(parsed_gt) == 0:
            return CANNOT_PARSE_GT_ANSWER
        parsed_completion = parse(completion, extraction_config=target)
        if len(parsed_completion) == 0:
            return CANNOT_PARSE_PREDICTION
        return SUCCESS if verify(parsed_gt, parsed_completion) else MATCHING_FAIL
    except ImportError:
        # Fallback: exact string matching
        clean = lambda s: s.strip().replace(" ", "").replace("{", "").replace("}", "")
        return SUCCESS if clean(completion) == clean(gt_answer) else MATCHING_FAIL
    except Exception:
        return MATCHING_FAIL


def _verify_model_answer(
    decoded_answer: str,
    gt_answer: str,
    ans_acc: torch.Tensor,
    acc_score: float,
    reward: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Score a model answer against ground truth."""
    math_result = verify_math_answer(decoded_answer, gt_answer)
    # Exact match fallback
    clean = lambda s: s.strip().replace(" ", "").replace("{", "").replace("}", "").replace(",", "")
    exact_match = SUCCESS if clean(decoded_answer) == clean(gt_answer) else MATCHING_FAIL

    if math_result == SUCCESS:
        ans_acc += 1
        reward += acc_score
    elif exact_match == SUCCESS:
        ans_acc += 1
        if math_result == CANNOT_PARSE_PREDICTION:
            reward += acc_score / 2
        else:
            reward += acc_score
    return reward, ans_acc


def math_reward_fn(
    input_ids: torch.Tensor,
    gt_answer: str,
    response_idx: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """
    Reward function for math tasks using <think>/<answer> tag format.

    Evaluates: (1) format correctness, (2) answer accuracy via symbolic math
    verification, (3) optional soft over-length punishment.

    Args:
        input_ids: Full token sequence (prompt + response).
        gt_answer: Ground truth answer string.
        response_idx: Tensor of [start, end] indices for the response.
        **kwargs: Must include 'tokenizer'; optionally 'tags', 'max_new_tokens',
            'soft_over_length_punishment', 'cache_length', 'eval_mode'.

    Returns:
        Tensor of [reward, format_accuracy, answer_accuracy].
    """
    tokenizer = kwargs["tokenizer"]
    eval_mode = kwargs.get("eval_mode", False)
    soft_over_length_punishment = kwargs.get("soft_over_length_punishment", False)
    acc_score = 10.0
    reward = torch.tensor(0.0)
    format_acc = torch.tensor(0.0)
    ans_acc = torch.tensor(0.0)
    s, e = response_idx[0], response_idx[1]

    length_reward = 0.0
    res_length = e.item() - s.item() + 1
    max_new_tokens = kwargs.get("max_new_tokens", -1) if not eval_mode else -1

    if not eval_mode and soft_over_length_punishment:
        cache_length = kwargs.get("cache_length", 1024)
        if max_new_tokens - cache_length < res_length < max_new_tokens:
            length_reward = ((max_new_tokens - cache_length) - res_length) / cache_length * acc_score

    if gt_answer is None:
        raise ValueError("no gt_answer is provided, please check your training dataset.")

    decoded = tokenizer.decode(input_ids[s : e + 1], skip_special_tokens=True)
    final_answer, processed = extract_solution(decoded)
    format_valid = validate_response_structure(processed, kwargs.get("tags"))

    if final_answer is not None:
        if eval_mode or format_valid:
            reward, ans_acc = _verify_model_answer(final_answer, gt_answer, ans_acc, acc_score, reward)
        if not eval_mode:
            reward = reward + length_reward

    if format_valid:
        format_acc += 1

    if not eval_mode and res_length >= max_new_tokens > 0:
        reward *= 0.0

    if not eval_mode:
        return torch.tensor([reward, format_acc, ans_acc]).to(input_ids.device)
    else:
        prompt = tokenizer.decode(input_ids[:s], skip_special_tokens=True)
        return {
            "prompt": prompt,
            "prediction": decoded,
            "gold": gt_answer,
            "parsed": final_answer,
            "format_valid": format_acc.item(),
            "ans_valid": ans_acc.item(),
            "response_length": res_length,
            "reward": reward.item(),
        }


def boxed_math_reward_fn(
    input_ids: torch.Tensor,
    gt_answer: str,
    response_idx: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """
    Reward function for math tasks requiring \\boxed{} format.

    Similar to math_reward_fn but expects answers in LaTeX \\boxed{} notation.

    Args:
        input_ids: Full token sequence (prompt + response).
        gt_answer: Ground truth answer string.
        response_idx: Tensor of [start, end] indices for the response.
        **kwargs: Must include 'tokenizer'.

    Returns:
        Tensor of [reward, format_accuracy, answer_accuracy].
    """
    tokenizer = kwargs["tokenizer"]
    eval_mode = kwargs.get("eval_mode", False)
    soft_over_length_punishment = kwargs.get("soft_over_length_punishment", False)
    acc_score = 10.0
    reward = torch.tensor(0.0)
    format_acc = torch.tensor(0.0)
    ans_acc = torch.tensor(0.0)
    s, e = response_idx[0], response_idx[1]

    length_reward = 0.0
    res_length = e.item() - s.item() + 1
    max_new_tokens = kwargs.get("max_new_tokens", -1) if not eval_mode else -1

    if not eval_mode and soft_over_length_punishment:
        cache_length = kwargs.get("cache_length", 1024)
        if max_new_tokens - cache_length < res_length < max_new_tokens:
            length_reward = ((max_new_tokens - cache_length) - res_length) / cache_length * acc_score

    if gt_answer is None:
        raise ValueError("no gt_answer is provided, please check your training dataset.")

    decoded = tokenizer.decode(input_ids[s : e + 1], skip_special_tokens=True)
    final_answer = extract_boxed_solution(decoded)
    format_valid = final_answer is not None

    tags = kwargs.get("tags")
    if tags:
        format_valid = format_valid and all(
            decoded.count(tags[tag]["text"]) == tags[tag]["num_occur"] for tag in tags
        )

    if final_answer is not None:
        if eval_mode or format_valid:
            reward, ans_acc = _verify_model_answer(final_answer, gt_answer, ans_acc, acc_score, reward)
        if not eval_mode:
            reward = reward + length_reward

    if format_valid:
        format_acc += 1

    if not eval_mode and res_length >= max_new_tokens > 0:
        reward *= 0.0

    if not eval_mode:
        return torch.tensor([reward, format_acc, ans_acc]).to(input_ids.device)
    else:
        prompt = tokenizer.decode(input_ids[:s], skip_special_tokens=True)
        return {
            "prompt": prompt,
            "prediction": decoded,
            "gold": gt_answer,
            "parsed": final_answer,
            "format_valid": format_acc.item(),
            "ans_valid": ans_acc.item(),
            "response_length": res_length,
            "reward": reward.item(),
        }


def code_reward_fn(
    input_ids: torch.Tensor,
    test_cases: str,
    response_idx: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """
    Reward function for code generation tasks.

    Extracts Python code from the response and verifies it against test cases
    using an external code verification API.

    Args:
        input_ids: Full token sequence (prompt + response).
        test_cases: JSON string or dict of input/output test cases.
        response_idx: Tensor of [start, end] indices for the response.
        **kwargs: Must include 'tokenizer' and 'url' (code verifier endpoint).

    Returns:
        Tensor of [reward, format_accuracy, answer_accuracy].
    """
    url = kwargs.get("url", "http://localhost:8000/check_correctness")
    tokenizer = kwargs["tokenizer"]
    eval_mode = kwargs.get("eval_mode", False)
    soft_over_length_punishment = kwargs.get("soft_over_length_punishment", False)
    acc_score = 10.0
    reward = torch.tensor(0.0)
    format_acc = torch.tensor(0.0)
    ans_acc = torch.tensor(0.0)
    s, e = response_idx[0], response_idx[1]

    length_reward = 0.0
    res_length = e.item() - s.item() + 1
    max_new_tokens = kwargs.get("max_new_tokens", -1) if not eval_mode else -1

    if not eval_mode and soft_over_length_punishment:
        cache_length = kwargs.get("cache_length", 1024)
        if max_new_tokens - cache_length < res_length < max_new_tokens:
            length_reward = ((max_new_tokens - cache_length) - res_length) / cache_length * acc_score

    decoded = tokenizer.decode(input_ids[s : e + 1], skip_special_tokens=True)
    solution = decoded.split("```python")[-1].split("```")[0]
    format_valid = "```python" in decoded and solution is not None

    if format_valid:
        format_acc += 1

    try:
        if not isinstance(test_cases, dict):
            test_cases = json.loads(test_cases)

        # NOTE: In production, this calls an external code verification API.
        # The check_correctness_code function is expected to be available
        # from the ColossalAI code reward utilities.
        try:
            from coati.distributed.reward.code_reward.utils import (
                check_correctness_code_api as check_correctness_code,
            )
            res, metadata = check_correctness_code(
                in_outs=test_cases, generation=solution, timeout=10, debug=False, url=url
            )
            success = all(r == 1 for r in res)
            if success:
                ans_acc += 1
                if eval_mode or format_valid:
                    reward += acc_score
                if not eval_mode:
                    reward = reward + length_reward
        except ImportError:
            pass

        if not eval_mode and res_length >= max_new_tokens > 0:
            reward *= 0.0
    except Exception:
        pass

    if not eval_mode:
        return torch.tensor([reward, format_acc, ans_acc]).to(input_ids.device)
    else:
        prompt = tokenizer.decode(input_ids[:s], skip_special_tokens=True)
        return {
            "prompt": prompt,
            "prediction": decoded,
            "test_cases": test_cases,
            "parsed": solution,
            "format_valid": format_acc.item(),
            "ans_valid": ans_acc.item(),
            "response_length": res_length,
            "reward": reward.item(),
        }
