"""
Tier 1: Tokenizer Compression

Uses an LLM tokenizer (tiktoken) as a learned codebook.
Text characters → token IDs, which are denser than raw bytes.
~2-3× compression on English text, essentially free (microseconds).
"""

import struct
from typing import Tuple, Dict
from collections import Counter

import tiktoken


# Default encoding — cl100k_base is used by GPT-4/3.5
DEFAULT_ENCODING = "cl100k_base"


def get_tokenizer(encoding_name: str = DEFAULT_ENCODING) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def tokenize(data: bytes, encoding_name: str = DEFAULT_ENCODING) -> Tuple[list, Dict[int, int]]:
    """
    Tokenize raw bytes into token IDs and compute frequency table.

    Returns:
        tokens: list of token IDs
        freq: frequency dict {token_id: count}
    """
    enc = get_tokenizer(encoding_name)
    text = data.decode("utf-8", errors="replace")
    tokens = enc.encode(text, allowed_special="all")
    freq = dict(Counter(tokens))
    return tokens, freq


def detokenize(tokens: list, encoding_name: str = DEFAULT_ENCODING) -> bytes:
    """Convert token IDs back to raw bytes."""
    enc = get_tokenizer(encoding_name)
    text = enc.decode(tokens)
    return text.encode("utf-8")


def tokens_to_bytes(tokens: list) -> bytes:
    """Pack token IDs into a compact byte representation.
    Each token ID is stored as a variable-length integer (1-3 bytes)
    since most token IDs are < 100k (fit in 17 bits).
    """
    result = bytearray()
    for t in tokens:
        if t < 128:
            result.append(t)
        elif t < 16384:
            result.append(0x80 | (t >> 7))
            result.append(t & 0x7F)
        else:
            result.append(0xC0 | (t >> 14))
            result.append(0x80 | ((t >> 7) & 0x7F))
            result.append(t & 0x7F)
    return bytes(result)


def bytes_to_tokens(data: bytes) -> list:
    """Unpack token IDs from compact byte representation."""
    tokens = []
    i = 0
    while i < len(data):
        b = data[i]
        if b < 0x80:
            tokens.append(b)
            i += 1
        elif b < 0xC0:
            val = ((b & 0x3F) << 7) | data[i + 1]
            tokens.append(val)
            i += 2
        else:
            val = ((b & 0x3F) << 14) | ((data[i + 1] & 0x7F) << 7) | data[i + 2]
            tokens.append(val)
            i += 3
    return tokens


def vocab_size(encoding_name: str = DEFAULT_ENCODING) -> int:
    """Return the vocabulary size of the tokenizer."""
    enc = get_tokenizer(encoding_name)
    return enc.n_vocab
