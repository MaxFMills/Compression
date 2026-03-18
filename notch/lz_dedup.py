"""
LZ-style deduplication pass for token streams.

Operates on token IDs (after tokenization). Finds repeated subsequences
and replaces them with (distance, length) back-references.

Output is a mixed stream of:
  - Literal tokens (flag=0, token_id)
  - Back-references (flag=1, distance, length)

This catches repeated phrases, paragraphs, and boilerplate that the
context model alone would miss.
"""

import struct
from typing import List, Tuple, Union

# Tuning parameters
MIN_MATCH_LEN = 3       # Minimum tokens for a back-reference to be worth it
MAX_MATCH_LEN = 258      # Maximum match length
WINDOW_SIZE = 8192       # How far back to search for matches
HASH_SIZE = 1 << 16      # Hash table size


def _hash3(tokens: List[int], pos: int) -> int:
    """Hash 3 consecutive tokens for the lookup table."""
    if pos + 2 >= len(tokens):
        return 0
    h = (tokens[pos] * 31337 + tokens[pos + 1] * 997 + tokens[pos + 2]) & (HASH_SIZE - 1)
    return h


def encode_lz(tokens: List[int]) -> Tuple[bytes, int, int]:
    """
    LZ-encode a token stream.

    Returns:
        encoded: byte stream of literals and back-references
        num_literals: count of literal tokens (needed for stats)
        num_refs: count of back-references
    """
    n = len(tokens)
    if n < MIN_MATCH_LEN:
        # Too short, just emit literals
        result = bytearray()
        for t in tokens:
            result.append(0)  # literal flag
            result += struct.pack(">H", t)
        return bytes(result), n, 0

    # Hash table: hash -> list of positions
    hash_table = {}
    result = bytearray()
    pos = 0
    num_literals = 0
    num_refs = 0

    while pos < n:
        best_dist = 0
        best_len = 0

        if pos + MIN_MATCH_LEN <= n:
            h = _hash3(tokens, pos)
            candidates = hash_table.get(h, [])

            # Search for best match among candidates
            for cand_pos in reversed(candidates):
                dist = pos - cand_pos
                if dist > WINDOW_SIZE:
                    continue

                # Compute match length
                match_len = 0
                while (pos + match_len < n
                       and match_len < MAX_MATCH_LEN
                       and tokens[cand_pos + match_len] == tokens[pos + match_len]):
                    match_len += 1

                if match_len >= MIN_MATCH_LEN and match_len > best_len:
                    best_len = match_len
                    best_dist = dist
                    if best_len >= MAX_MATCH_LEN:
                        break

            # Update hash table
            if h not in hash_table:
                hash_table[h] = []
            hash_table[h].append(pos)
            # Prune old entries
            if len(hash_table[h]) > 64:
                hash_table[h] = hash_table[h][-32:]

        if best_len >= MIN_MATCH_LEN:
            # Emit back-reference: flag=1, distance (2 bytes), length (2 bytes)
            result.append(1)
            result += struct.pack(">HH", best_dist, best_len)
            # Add intermediate positions to hash table
            for i in range(1, best_len):
                if pos + i + MIN_MATCH_LEN <= n:
                    ih = _hash3(tokens, pos + i)
                    if ih not in hash_table:
                        hash_table[ih] = []
                    hash_table[ih].append(pos + i)
            pos += best_len
            num_refs += 1
        else:
            # Emit literal: flag=0, token_id (2 bytes)
            result.append(0)
            result += struct.pack(">H", tokens[pos])
            pos += 1
            num_literals += 1

    return bytes(result), num_literals, num_refs


def decode_lz(data: bytes) -> List[int]:
    """
    Decode an LZ-encoded byte stream back to token IDs.
    """
    tokens = []
    pos = 0

    while pos < len(data):
        flag = data[pos]
        pos += 1

        if flag == 0:
            # Literal
            token_id = struct.unpack(">H", data[pos:pos + 2])[0]
            pos += 2
            tokens.append(token_id)
        elif flag == 1:
            # Back-reference
            dist = struct.unpack(">H", data[pos:pos + 2])[0]
            length = struct.unpack(">H", data[pos + 2:pos + 4])[0]
            pos += 4
            start = len(tokens) - dist
            for i in range(length):
                tokens.append(tokens[start + i])
        else:
            raise ValueError(f"Invalid LZ flag: {flag}")

    return tokens
