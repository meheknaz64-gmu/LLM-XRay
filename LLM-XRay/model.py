"""Local Hugging Face model loading, X-Ray inspection, and traced token generation."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch
from sklearn.decomposition import PCA
from transformers import AutoModelForCausalLM

from tokenizer import (
    DEFAULT_SYSTEM_PROMPT,
    MODEL_NAME,
    build_chat_prompt,
    format_token_label,
    load_tokenizer,
    tokenize_text,
)

MAX_XRAY_TOKENS = 128


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select the safest and fastest local device/dtype automatically."""
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    # Benchmarked on this CPU: float32 + sdpa is 2.3x faster than bfloat16 (3.04 vs 1.32 tok/s)
    return "cpu", torch.float32


def load_model_bundle(model_name: str = MODEL_NAME) -> dict[str, Any]:
    """Load Qwen2.5-1.5B-Instruct locally with fast cache lookup and eager attention."""
    device, dtype = get_device_and_dtype()
    tokenizer = load_tokenizer(model_name)

    def _load(local_only: bool):
        load_kwargs: dict[str, Any] = {
            "attn_implementation": "eager",  # Required so outputs.attentions returns real weights
            "low_cpu_mem_usage": True,
            "local_files_only": local_only,
        }
        try:
            return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, **load_kwargs)
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, **load_kwargs)

    try:
        model = _load(local_only=True)
    except Exception:
        model = _load(local_only=False)

    if device != "cpu":
        model.to(device)
    model.eval()

    config = model.config
    total_params = sum(p.numel() for p in model.parameters())

    stop_token_ids = set()
    if tokenizer.eos_token_id is not None:
        stop_token_ids.add(int(tokenizer.eos_token_id))
    for special_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(special_tok)
        if tid is not None and tid != tokenizer.unk_token_id:
            stop_token_ids.add(int(tid))

    return {
        "model_name": model_name,
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "num_layers": int(config.num_hidden_layers),
        "num_heads": int(config.num_attention_heads),
        "num_kv_heads": int(getattr(config, "num_key_value_heads", config.num_attention_heads)),
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(getattr(config, "intermediate_size", 0)),
        "vocab_size": int(config.vocab_size),
        "total_params": int(total_params),
        "stop_token_ids": stop_token_ids,
    }


def compute_vector_stats(vector: np.ndarray) -> dict[str, float]:
    """Compute summary statistics for a single embedding or hidden-state vector."""
    arr = np.asarray(vector, dtype=np.float32)
    return {
        "dim": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "l2_norm": float(np.linalg.norm(arr)),
    }


def run_pca_2d(matrix: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Project vectors of shape (n_samples, dim) to 2D safely for any sample count."""
    arr = np.asarray(matrix, dtype=np.float32)
    n_samples, n_features = arr.shape
    if n_samples == 0:
        return np.zeros((0, 2), dtype=np.float32), [0.0, 0.0]
    if n_samples == 1:
        return np.zeros((1, 2), dtype=np.float32), [100.0, 0.0]

    n_components = min(2, n_samples, n_features)
    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(arr)
    ratios = [float(r * 100.0) for r in pca.explained_variance_ratio_]

    if n_components == 1:
        reduced = np.hstack([reduced, np.zeros((n_samples, 1), dtype=np.float32)])
        ratios.append(0.0)

    return reduced.astype(np.float32), ratios


def _apply_top_k_top_p_filters(
    logits_1d: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """Apply temperature scaling, Top-K, and Top-P nucleus filtering to 1D logits."""
    if temperature <= 0:
        return logits_1d

    scaled = logits_1d / max(float(temperature), 1e-5)

    # Top-K filter
    if top_k is not None and 0 < top_k < scaled.numel():
        top_vals, _ = torch.topk(scaled, k=int(top_k))
        threshold = top_vals[-1]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, float("-inf")), scaled)

    # Top-P (nucleus) filter
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_mask = cumulative_probs > float(top_p)
        # Always keep at least the single most probable token
        sorted_mask[0] = False
        if sorted_mask.numel() > 1:
            sorted_mask[1:] = sorted_mask[:-1].clone()
            sorted_mask[0] = False

        indices_to_remove = sorted_indices[sorted_mask]
        scaled = scaled.clone()
        scaled[indices_to_remove] = float("-inf")

    return scaled


def _extract_top_predictions(
    tokenizer,
    raw_logits: np.ndarray,
    temperature: float = 1.0,
    top_n: int = 15,
) -> tuple[list[dict[str, Any]], float]:
    """Compute top-N token logits and softmax probabilities plus Shannon entropy."""
    logits_t = torch.from_numpy(raw_logits.astype(np.float32))
    raw_probs_t = torch.softmax(logits_t, dim=-1)

    effective_temp = max(float(temperature), 1e-5) if temperature > 0 else 1.0
    scaled_probs_t = torch.softmax(logits_t / effective_temp, dim=-1)

    # Shannon entropy (in nats) of temperature-adjusted distribution
    safe_probs = torch.clamp(scaled_probs_t, min=1e-12)
    entropy = float(-(scaled_probs_t * torch.log(safe_probs)).sum().item())

    top_k = min(int(top_n), logits_t.numel())
    top_probs, top_indices = torch.topk(scaled_probs_t, k=top_k)

    predictions: list[dict[str, Any]] = []
    for rank in range(top_k):
        tid = int(top_indices[rank].item())
        decoded = tokenizer.decode([tid])
        raw_tok = tokenizer.convert_ids_to_tokens([tid])[0]
        predictions.append(
            {
                "rank": rank + 1,
                "token_id": tid,
                "token": decoded,
                "label": format_token_label(decoded),
                "raw_token": raw_tok,
                "logit": float(logits_t[tid].item()),
                "probability": float(top_probs[rank].item()),
                "raw_probability": float(raw_probs_t[tid].item()),
            }
        )
    return predictions, entropy


def inspect_forward_pass(
    bundle: dict[str, Any],
    text: str,
    top_n_logits: int = 15,
    temperature: float = 1.0,
    max_xray_tokens: int = MAX_XRAY_TOKENS,
) -> dict[str, Any]:
    """Run a full X-Ray forward pass extracting tokens, embeddings, hidden states, attentions, and logits."""
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]

    tok_info = tokenize_text(tokenizer, text, add_special_tokens=False)
    truncated = False
    if len(tok_info["token_ids"]) > max_xray_tokens:
        truncated = True
        tok_info["input_ids"] = tok_info["input_ids"][:, :max_xray_tokens]
        tok_info["token_ids"] = tok_info["token_ids"][:max_xray_tokens]
        tok_info["raw_tokens"] = tok_info["raw_tokens"][:max_xray_tokens]
        tok_info["tokens"] = tok_info["tokens"][:max_xray_tokens]
        tok_info["labels"] = tok_info["labels"][:max_xray_tokens]
        tok_info["unique_labels"] = tok_info["unique_labels"][:max_xray_tokens]
        tok_info["rows"] = tok_info["rows"][:max_xray_tokens]

    if len(tok_info["token_ids"]) == 0:
        raise ValueError("Input produced zero tokens. Please enter some text.")

    input_ids = tok_info["input_ids"].to(device)
    t0 = time.perf_counter()

    with torch.inference_mode():
        embeddings_tensor = model.get_input_embeddings()(input_ids)
        try:
            outputs = model(
                input_ids=input_ids,
                output_attentions=True,
                output_hidden_states=True,
                use_cache=False,
                logits_to_keep=1,
            )
        except TypeError:
            outputs = model(
                input_ids=input_ids,
                output_attentions=True,
                output_hidden_states=True,
                use_cache=False,
            )

    elapsed = time.perf_counter() - t0

    embeddings = embeddings_tensor[0].detach().to(dtype=torch.float32, device="cpu").numpy()
    hidden_states = [
        hs[0].detach().to(dtype=torch.float32, device="cpu").numpy()
        for hs in outputs.hidden_states
    ]
    attentions = [
        att[0].detach().to(dtype=torch.float32, device="cpu").numpy()
        for att in outputs.attentions
    ] if outputs.attentions is not None else []

    last_logits = outputs.logits[0, -1].detach().to(dtype=torch.float32, device="cpu").numpy()
    top_predictions, entropy = _extract_top_predictions(
        tokenizer, last_logits, temperature=temperature, top_n=top_n_logits
    )

    # Layer-by-layer hidden state summary stats (0 = input embeddings, 1..N = Transformer layers)
    layer_stats: list[dict[str, Any]] = []
    for idx, hs in enumerate(hidden_states):
        token_norms = np.linalg.norm(hs, axis=-1)
        layer_stats.append(
            {
                "layer_idx": idx,
                "label": "Embeddings" if idx == 0 else f"Layer {idx}",
                "mean_l2_norm": float(np.mean(token_norms)),
                "max_l2_norm": float(np.max(token_norms)),
                "mean": float(np.mean(hs)),
                "std": float(np.std(hs)),
                "min": float(np.min(hs)),
                "max": float(np.max(hs)),
            }
        )

    return {
        "text": text,
        "truncated": truncated,
        "tokenization": tok_info,
        "embeddings": embeddings,
        "hidden_states": hidden_states,
        "attentions": attentions,
        "layer_stats": layer_stats,
        "last_logits": last_logits,
        "top_predictions": top_predictions,
        "entropy": entropy,
        "temperature_used": temperature,
        "forward_time_seconds": elapsed,
        "has_attentions": len(attentions) > 0,
    }


def generate_with_trace(
    bundle: dict[str, Any],
    user_prompt: str,
    max_new_tokens: int = 40,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Generate a response from Qwen2.5-1.5B-Instruct while logging every token step."""
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]
    stop_token_ids: set[int] = bundle["stop_token_ids"]

    chat_prompt = build_chat_prompt(tokenizer, user_prompt, system_prompt=system_prompt)
    encoded = tokenizer(chat_prompt, return_tensors="pt", add_special_tokens=False)
    prompt_ids = encoded["input_ids"].to(device)
    prompt_token_count = int(prompt_ids.shape[1])

    generated_ids: list[int] = []
    steps: list[dict[str, Any]] = []
    stop_reason = "max_new_tokens"

    t0 = time.perf_counter()
    past_key_values = None
    next_input_ids = prompt_ids

    # Temporarily switch to fused SDPA attention for faster generation (~2x speedup on CPU),
    # then restore eager attention so the X-Ray tab can keep extracting real attention weights.
    switched_to_sdpa = False
    if hasattr(model, "set_attn_implementation"):
        try:
            model.set_attn_implementation("sdpa")
            switched_to_sdpa = True
        except Exception:
            switched_to_sdpa = False

    try:
        with torch.inference_mode():
            supports_logits_to_keep = True
            for step_idx in range(1, int(max_new_tokens) + 1):
                call_kwargs: dict[str, Any] = {
                    "input_ids": next_input_ids,
                    "past_key_values": past_key_values,
                    "use_cache": True,
                }
                if supports_logits_to_keep and step_idx == 1:
                    call_kwargs["logits_to_keep"] = 1
                try:
                    outputs = model(**call_kwargs)
                except TypeError:
                    supports_logits_to_keep = False
                    call_kwargs.pop("logits_to_keep", None)
                    outputs = model(**call_kwargs)

                past_key_values = outputs.past_key_values
                logits_1d = outputs.logits[0, -1].to(dtype=torch.float32)

                if temperature <= 0:
                    raw_probs = torch.softmax(logits_1d, dim=-1)
                    next_token_id = int(torch.argmax(logits_1d).item())
                    chosen_prob = float(raw_probs[next_token_id].item())
                    chosen_raw_prob = chosen_prob
                    display_probs = raw_probs
                else:
                    filtered_logits = _apply_top_k_top_p_filters(
                        logits_1d, temperature=temperature, top_k=top_k, top_p=top_p
                    )
                    sampling_probs = torch.softmax(filtered_logits, dim=-1)
                    next_token_id = int(torch.multinomial(sampling_probs, num_samples=1).item())
                    chosen_prob = float(sampling_probs[next_token_id].item())
                    log_z = torch.logsumexp(logits_1d, dim=-1)
                    chosen_raw_prob = float(torch.exp(logits_1d[next_token_id] - log_z).item())
                    display_probs = sampling_probs

                if next_token_id in stop_token_ids:
                    stop_reason = f"eos ({tokenizer.decode([next_token_id])!r})"
                    break

                generated_ids.append(next_token_id)
                decoded_token = tokenizer.decode([next_token_id])
                raw_token = tokenizer.convert_ids_to_tokens([next_token_id])[0]
                cumulative_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

                # Top-5 competing candidates at this exact generation step
                top_cands_probs, top_cands_ids = torch.topk(display_probs, k=min(5, display_probs.numel()))
                top_candidates = []
                for k in range(top_cands_ids.numel()):
                    cid = int(top_cands_ids[k].item())
                    c_decoded = tokenizer.decode([cid])
                    top_candidates.append(
                        {
                            "token_id": cid,
                            "token": c_decoded,
                            "label": format_token_label(c_decoded),
                            "logit": float(logits_1d[cid].item()),
                            "probability": float(top_cands_probs[k].item()),
                            "chosen": cid == next_token_id,
                        }
                    )

                step_info = {
                    "step": step_idx,
                    "token_id": next_token_id,
                    "token": decoded_token,
                    "label": format_token_label(decoded_token),
                    "raw_token": raw_token,
                    "logit": float(logits_1d[next_token_id].item()),
                    "probability": chosen_prob,
                    "raw_probability": chosen_raw_prob,
                    "cumulative_text": cumulative_text,
                    "top_candidates": top_candidates,
                }
                steps.append(step_info)

                if on_step is not None:
                    on_step(step_info)

                next_input_ids = torch.tensor([[next_token_id]], device=device, dtype=prompt_ids.dtype)
    finally:
        if switched_to_sdpa and hasattr(model, "set_attn_implementation"):
            try:
                model.set_attn_implementation("eager")
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    final_response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    tokens_per_sec = len(generated_ids) / elapsed if elapsed > 0 else 0.0

    # Safe entropy calculation for summary display
    avg_confidence = (
        float(np.mean([s["probability"] for s in steps])) if steps else 0.0
    )
    perplexity = (
        float(math.exp(-np.mean([math.log(max(s["raw_probability"], 1e-12)) for s in steps])))
        if steps
        else 0.0
    )

    return {
        "user_prompt": user_prompt,
        "chat_prompt": chat_prompt,
        "prompt_token_count": prompt_token_count,
        "response_text": final_response,
        "generated_ids": generated_ids,
        "steps": steps,
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_per_sec,
        "avg_confidence": avg_confidence,
        "perplexity": perplexity,
        "params": {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        },
    }
