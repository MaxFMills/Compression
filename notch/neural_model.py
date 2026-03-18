"""
Tier 3: Neural Model Compression.

Uses a small transformer (distilgpt2, ~82M params) to predict the next
token at each position. The model's probability distribution drives
arithmetic coding, producing dramatically better compression than
statistical context models.

The model is the "rod" — a shared understanding of language. The
compressed output is the "notch" — a tiny residual that captures only
what the model didn't predict.

Requires: pip install transformers torch
"""

import sys
from typing import List, Tuple, Optional

try:
    import torch
    import torch.nn.functional as F
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import numpy as np
from notch.arithmetic import ArithmeticEncoder, ArithmeticDecoder

# Model config
MODEL_NAME = "distilgpt2"
CONTEXT_WINDOW = 256   # how many tokens of context to feed the model
PRECISION_BITS = 14    # quantize model probs to this many bits for arithmetic coding


def _check_available():
    if not HAS_TORCH:
        print("Tier 3 requires PyTorch and transformers.", file=sys.stderr)
        print("Install with: pip install transformers torch", file=sys.stderr)
        return False
    return True


def _load_model():
    """Load distilgpt2 model and tokenizer. Cached after first call."""
    if not hasattr(_load_model, '_cache'):
        print("  Loading neural model (distilgpt2)...", file=sys.stderr)
        tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
        model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
        model.eval()
        # CPU is faster for sequential single-token inference (no GPU sync overhead)
        # Use CUDA only if available (large batch benefit), skip MPS
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
        model = model.to(device)
        _load_model._cache = (model, tokenizer, device)
        print(f"  Model loaded on {device}", file=sys.stderr)
    return _load_model._cache


def _get_probs(model, device, input_ids: torch.Tensor) -> torch.Tensor:
    """Get next-token probability distribution from model."""
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits[:, -1, :]  # last position
        probs = F.softmax(logits, dim=-1)
    return probs[0]  # (vocab_size,)


def _probs_to_cumfreq(probs: torch.Tensor, vocab_size: int) -> Tuple[List[int], int]:
    """
    Convert float probabilities to integer cumulative frequencies
    for arithmetic coding. Uses numpy for speed on 50K vocab.
    """
    total = 1 << PRECISION_BITS
    int_probs = (probs * total).cpu().numpy().astype(np.int64)
    int_probs = np.clip(int_probs, 1, None)
    actual_total = int(int_probs.sum())
    cum = np.zeros(vocab_size + 1, dtype=np.int64)
    np.cumsum(int_probs, out=cum[1:])
    return cum.tolist(), actual_total


def encode_neural(text: str) -> Tuple[bytes, List[int]]:
    """
    Encode text using neural model predictions + arithmetic coding.

    Returns:
        compressed: compressed byte stream
        token_ids: the GPT-2 token IDs (needed for header)
    """
    if not _check_available():
        raise RuntimeError("Tier 3 not available")

    model, tokenizer, device = _load_model()
    vocab_size = tokenizer.vocab_size

    # Tokenize with GPT-2 tokenizer
    token_ids = tokenizer.encode(text)
    n = len(token_ids)

    encoder = ArithmeticEncoder()

    # First token: uniform distribution (no context)
    uniform_cum = list(range(vocab_size + 1))
    encoder.encode_symbol(uniform_cum, token_ids[0], vocab_size)

    # Subsequent tokens: use model predictions
    for i in range(1, n):
        # Context: up to CONTEXT_WINDOW previous tokens
        ctx_start = max(0, i - CONTEXT_WINDOW)
        ctx_ids = token_ids[ctx_start:i]
        input_tensor = torch.tensor([ctx_ids], device=device)

        probs = _get_probs(model, device, input_tensor)
        cum_freq, total = _probs_to_cumfreq(probs, vocab_size)
        encoder.encode_symbol(cum_freq, token_ids[i], total)

        if (i + 1) % 100 == 0:
            print(f"  Encoding: {i+1}/{n} tokens...", file=sys.stderr)

    print(f"  Encoding complete: {n} tokens", file=sys.stderr)
    return encoder.finish(), token_ids


def decode_neural(compressed: bytes, num_tokens: int) -> str:
    """
    Decode compressed data using neural model predictions.
    """
    if not _check_available():
        raise RuntimeError("Tier 3 not available")

    model, tokenizer, device = _load_model()
    vocab_size = tokenizer.vocab_size

    decoder = ArithmeticDecoder(compressed)

    # First token: uniform distribution
    uniform_cum = list(range(vocab_size + 1))
    first_token = decoder.decode_symbol(uniform_cum, vocab_size)
    token_ids = [first_token]

    # Subsequent tokens: use model predictions
    for i in range(1, num_tokens):
        ctx_start = max(0, i - CONTEXT_WINDOW)
        ctx_ids = token_ids[ctx_start:i]
        input_tensor = torch.tensor([ctx_ids], device=device)

        probs = _get_probs(model, device, input_tensor)
        cum_freq, total = _probs_to_cumfreq(probs, vocab_size)
        token = decoder.decode_symbol(cum_freq, total)
        token_ids.append(token)

        if (i + 1) % 100 == 0:
            print(f"  Decoding: {i+1}/{num_tokens} tokens...", file=sys.stderr)

    print(f"  Decoding complete: {num_tokens} tokens", file=sys.stderr)
    return tokenizer.decode(token_ids)
