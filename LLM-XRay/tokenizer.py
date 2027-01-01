"""Tokenization helpers for Qwen2.5-1.5B-Instruct in LLM X-Ray."""

from __future__ import annotations

from typing import Any

from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, clear, and concise AI assistant running locally via Qwen2.5-1.5B-Instruct."
)


def load_tokenizer(model_name: str = MODEL_NAME):
    """Load the Hugging Face AutoTokenizer for Qwen2.5 (prefers local cache for instant startup)."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name)


def format_token_label(token_text: str) -> str:
    """Make whitespace and control characters visible in UI chips and charts."""
    if token_text == "":
        return "∅"
    display = (
        token_text.replace("\r\n", "↵")
        .replace("\n", "↵")
        .replace("\r", "↵")
        .replace("\t", "⇥")
        .replace(" ", "␣")
    )
    return display


def make_unique_labels(labels: list[str]) -> list[str]:
    """Ensure heatmap axis labels remain distinct while staying readable."""
    seen: dict[str, int] = {}
    unique: list[str] = []
    for label in labels:
        count = seen.get(label, 0)
        seen[label] = count + 1
        if count == 0:
            unique.append(label)
        else:
            unique.append(f"{label} #{count + 1}")
    return unique


def tokenize_text(tokenizer, text: str, add_special_tokens: bool = False) -> dict[str, Any]:
    """Tokenize input text and return both tensor IDs and readable metadata."""
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=add_special_tokens,
    )
    token_ids: list[int] = encoded["input_ids"][0].tolist()
    raw_tokens: list[str] = tokenizer.convert_ids_to_tokens(token_ids)
    decoded_tokens: list[str] = [tokenizer.decode([tid]) for tid in token_ids]
    display_labels: list[str] = [format_token_label(tok) for tok in decoded_tokens]
    unique_labels: list[str] = make_unique_labels(display_labels)

    rows = [
        {
            "Position": idx,
            "Token": decoded_tokens[idx],
            "Display": display_labels[idx],
            "Raw Vocab Token": raw_tokens[idx],
            "Token ID": token_ids[idx],
            "Bytes": len(decoded_tokens[idx].encode("utf-8")),
        }
        for idx in range(len(token_ids))
    ]

    return {
        "text": text,
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded.get("attention_mask"),
        "token_ids": token_ids,
        "raw_tokens": raw_tokens,
        "tokens": decoded_tokens,
        "labels": display_labels,
        "unique_labels": unique_labels,
        "rows": rows,
    }


def build_chat_prompt(
    tokenizer,
    user_prompt: str,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Format the user prompt with Qwen2.5's chat template for instruct generation."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
