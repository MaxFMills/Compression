"""
Tier 2: Static Probability Table + Arithmetic Coding

Builds a frequency/probability model from token statistics.
Two modes:
  - Adaptive: builds frequencies from the data itself (self-model)
  - Pretrained: loads a pre-computed frequency table from English text corpus

The frequency table drives the arithmetic coder for ~2-4× additional compression.
"""

import json
import os
import struct
from typing import Dict, List, Tuple
from collections import Counter

from notch.arithmetic import ArithmeticEncoder, ArithmeticDecoder, build_cumulative_freq


# Path to bundled frequency table
FREQ_TABLE_PATH = os.path.join(os.path.dirname(__file__), "data", "token_freq.json")


def build_adaptive_model(tokens: List[int], vocab_size: int) -> Dict[int, int]:
    """Build frequency table from the tokens themselves.
    This is included in the compressed output as a small header."""
    return dict(Counter(tokens))


def load_pretrained_model() -> Dict[int, int]:
    """Load pre-computed token frequency table."""
    if os.path.exists(FREQ_TABLE_PATH):
        with open(FREQ_TABLE_PATH, "r") as f:
            raw = json.load(f)
            return {int(k): v for k, v in raw.items()}
    return {}


def save_pretrained_model(freq: Dict[int, int]):
    """Save a frequency table for reuse."""
    os.makedirs(os.path.dirname(FREQ_TABLE_PATH), exist_ok=True)
    with open(FREQ_TABLE_PATH, "w") as f:
        json.dump({str(k): v for k, v in freq.items()}, f)


def encode_with_model(tokens: List[int], freq: Dict[int, int], vocab_size: int) -> bytes:
    """
    Arithmetic-encode a token sequence using the given frequency model.

    Returns compressed bytes.
    """
    cum_freq, total = build_cumulative_freq(freq, vocab_size)
    encoder = ArithmeticEncoder()

    for token in tokens:
        encoder.encode_symbol(cum_freq, token, total)

    return encoder.finish()


def decode_with_model(
    compressed: bytes, freq: Dict[int, int], vocab_size: int, num_tokens: int
) -> List[int]:
    """
    Arithmetic-decode compressed bytes back into token sequence.

    num_tokens: how many tokens to decode (must match original).
    """
    cum_freq, total = build_cumulative_freq(freq, vocab_size)
    decoder = ArithmeticDecoder(compressed)

    tokens = []
    for _ in range(num_tokens):
        symbol = decoder.decode_symbol(cum_freq, total)
        tokens.append(symbol)

    return tokens


def serialize_freq_table(freq: Dict[int, int]) -> bytes:
    """Compact serialization of frequency table for embedding in .notch header."""
    # Format: [num_entries (4 bytes)] + [token_id (3 bytes) + count (4 bytes)] * n
    entries = [(k, v) for k, v in freq.items() if v > 0]
    result = struct.pack(">I", len(entries))
    for token_id, count in entries:
        # 3 bytes for token ID (max ~100k), 4 bytes for count
        result += struct.pack(">I", token_id)[1:]  # 3 bytes
        result += struct.pack(">I", count)
    return result


def deserialize_freq_table(data: bytes) -> Tuple[Dict[int, int], int]:
    """Deserialize frequency table. Returns (freq_dict, bytes_consumed)."""
    num_entries = struct.unpack(">I", data[:4])[0]
    freq = {}
    offset = 4
    for _ in range(num_entries):
        token_id = struct.unpack(">I", b"\x00" + data[offset:offset + 3])[0]
        count = struct.unpack(">I", data[offset + 3:offset + 7])[0]
        freq[token_id] = count
        offset += 7
    return freq, offset
