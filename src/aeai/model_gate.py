"""Reject base models above the size limit before training starts."""

from __future__ import annotations


def estimate_transformer_params(config: dict) -> int:
    """Rough Llama-style parameter count from a config dict.

    Used as a gate so a 7B checkpoint is refused before the weights download.
    """
    hidden = int(config["hidden_size"])
    layers = int(config["num_hidden_layers"])
    vocab = int(config["vocab_size"])
    intermediate = int(config["intermediate_size"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads", heads))
    head_dim = hidden // heads
    attention = hidden * hidden + 2 * (kv_heads * head_dim) * hidden + hidden * hidden
    mlp = 3 * hidden * intermediate
    embeddings = vocab * hidden
    output = 0 if config.get("tie_word_embeddings", True) else vocab * hidden
    return embeddings + output + layers * (attention + mlp)


def assert_small_enough(config: dict, limit: int = 2_000_000_000) -> int:
    estimate = estimate_transformer_params(config)
    # Slack covers norms and small embedding differences.
    if estimate > int(limit * 1.08):
        raise SystemExit(
            f"Refusing {estimate / 1e9:.2f}B parameters. The limit is {limit / 1e9:.1f}B. "
            "Set model_name in configs/train.toml to a smaller checkpoint."
        )
    return estimate
