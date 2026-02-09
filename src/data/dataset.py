"""
Dataset loading and collation for GRPO training.

Provides:
- RawConversationDataset: Loads JSONL prompt datasets and tokenizes on-the-fly
- collate_fn_grpo: Batches tokenized samples for GRPO training
"""

from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

try:
    import jsonlines
except ImportError:
    jsonlines = None


def apply_chat_template_and_mask(
    tokenizer: PreTrainedTokenizer,
    message: Dict,
    max_length: int,
    system_prompt: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    """
    Apply chat template to a conversation message and create attention mask.

    Args:
        tokenizer: HuggingFace tokenizer with chat template support.
        message: Conversation dict with 'messages' key containing role/content pairs.
        max_length: Maximum sequence length for truncation.
        system_prompt: Optional system prompt to prepend.

    Returns:
        Dict with 'input_ids', 'attention_mask', and 'labels' tensors.
    """
    messages = message.get("messages", message.get("conversations", []))

    if system_prompt and (not messages or messages[0].get("role") != "system"):
        messages = [{"role": "system", "content": system_prompt}] + messages

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )

    input_ids = encoded["input_ids"].squeeze(0)
    attention_mask = encoded["attention_mask"].squeeze(0)
    labels = input_ids.clone()

    # Mask padding tokens in labels
    labels[attention_mask == 0] = -100

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

    # Preserve ground truth answer if present
    if "gt_answer" in message:
        result["gt_answer"] = message["gt_answer"]
    if "test_cases" in message:
        result["test_cases"] = message["test_cases"]

    return result


class RawConversationDataset(Dataset):
    """
    Raw conversation dataset for GRPO training prompts.

    Loads JSONL files where each line contains a conversation with prompt
    messages. Tokenization is performed lazily on first access and cached.

    Args:
        tokenizer: HuggingFace tokenizer for encoding conversations.
        input_file: Path to JSONL file with conversation data.
        max_length: Maximum sequence length for tokenization.
        system_prompt: System prompt to prepend to each conversation.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        input_file: str,
        max_length: int,
        system_prompt: str,
    ) -> None:
        if jsonlines is None:
            raise ImportError("jsonlines is required: pip install jsonlines")

        self.tokenizer = tokenizer
        self.raw_texts: List[Dict] = []
        with jsonlines.open(input_file) as f:
            for line in f:
                self.raw_texts.append(line)
        self.tokenized_texts: List[Optional[Dict]] = [None] * len(self.raw_texts)
        self.max_length = max_length
        self.system_prompt = system_prompt

    def __len__(self) -> int:
        return len(self.raw_texts)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if self.tokenized_texts[index] is None:
            message = self.raw_texts[index]
            tokens = apply_chat_template_and_mask(
                self.tokenizer, message, self.max_length, self.system_prompt
            )
            self.tokenized_texts[index] = dict(tokens)
        return self.tokenized_texts[index]


def collate_fn_grpo(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for GRPO training batches.

    Stacks tokenized samples and preserves auxiliary fields (gt_answer, test_cases)
    needed for reward computation.

    Args:
        batch: List of sample dicts from RawConversationDataset.

    Returns:
        Collated batch dict with stacked tensors and optional metadata lists.
    """
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]

    input_ids = torch.stack(input_ids)
    attention_mask = torch.stack(attention_mask)
    labels = torch.stack(labels)

    ret = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

    if "test_cases" in batch[0]:
        ret["test_cases"] = [item["test_cases"] for item in batch]
    if "gt_answer" in batch[0]:
        ret["gt_answer"] = [item["gt_answer"] for item in batch]

    return ret
