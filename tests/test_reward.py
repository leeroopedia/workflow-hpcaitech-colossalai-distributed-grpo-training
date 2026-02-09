"""Tests for reward functions."""

from src.reward.reward_fn import (
    extract_solution,
    extract_boxed_solution,
    validate_response_structure,
)


def test_extract_solution_with_tags():
    text = "<think>Let me think...</think><answer>42</answer>"
    answer, processed = extract_solution(text)
    assert answer == "42"


def test_extract_solution_no_tags():
    text = "The answer is 42."
    answer, processed = extract_solution(text)
    assert answer is None


def test_extract_boxed_solution():
    text = "The answer is \\boxed{42}."
    answer = extract_boxed_solution(text)
    assert answer == "42"


def test_extract_boxed_solution_missing():
    text = "The answer is 42."
    answer = extract_boxed_solution(text)
    assert answer is None


def test_validate_response_structure_valid():
    text = "<think>reasoning</think><answer>42</answer>"
    tags = {
        "think_start": {"text": "<think>", "num_occur": 1},
        "think_end": {"text": "</think>", "num_occur": 1},
        "answer_start": {"text": "<answer>", "num_occur": 1},
        "answer_end": {"text": "</answer>", "num_occur": 1},
    }
    assert validate_response_structure(text, tags) is True


def test_validate_response_structure_invalid():
    text = "<think>reasoning</think>"  # Missing answer tags
    tags = {
        "answer_start": {"text": "<answer>", "num_occur": 1},
        "answer_end": {"text": "</answer>", "num_occur": 1},
    }
    assert validate_response_structure(text, tags) is False


def test_validate_response_structure_no_tags():
    assert validate_response_structure("anything", None) is True
    assert validate_response_structure("anything", {}) is True
