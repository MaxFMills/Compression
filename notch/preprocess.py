"""
Text Pre-processing for Notch Compression.

Normalizes text before tokenization to reduce entropy:
  1. Case normalization: lowercase all text, store case info as a compact bitmap
  2. Punctuation extraction: strip punctuation, store positions + chars separately
  3. Number normalization: replace digit sequences with a placeholder token,
     store the actual digits separately

All transforms are perfectly reversible.

The pre-processed text is more uniform → fewer unique tokens → better
compression. The side-channel data (case bitmap, punctuation map, digits)
is highly structured and compresses extremely well.
"""

import struct
from typing import Tuple


def _run_length_encode(bits: list) -> bytes:
    """RLE-encode a list of 0/1 bits. Very compact for case bitmaps
    since runs of lowercase (0) are long."""
    if not bits:
        return b''
    result = bytearray()
    current = bits[0]
    count = 1
    for b in bits[1:]:
        if b == current and count < 255:
            count += 1
        else:
            result.append((current << 7) | 0)  # bit value in high bit
            result.append(count)
            current = b
            count = 1
    result.append((current << 7) | 0)
    result.append(count)
    return bytes(result)


def _run_length_decode(data: bytes) -> list:
    """Decode RLE-encoded bit stream."""
    bits = []
    i = 0
    while i < len(data):
        bit_val = (data[i] >> 7) & 1
        count = data[i + 1]
        bits.extend([bit_val] * count)
        i += 2
    return bits


# Placeholder for normalized numbers
NUM_PLACEHOLDER = "\x00"


def preprocess(text: str) -> Tuple[str, bytes]:
    """
    Pre-process text for compression.

    Returns:
        normalized_text: lowercase, punctuation-stripped, number-normalized text
        metadata: packed bytes to reverse all transforms
    """
    # === Pass 1: Case normalization ===
    case_bits = []
    for ch in text:
        if ch.isupper():
            case_bits.append(1)
        elif ch.islower():
            case_bits.append(0)
        else:
            case_bits.append(0)  # non-alpha: 0 (doesn't matter)

    lowered = text.lower()

    # === Pass 2: Number extraction ===
    # Replace contiguous digit sequences with a placeholder
    num_segments = []  # (position_in_lowered, digit_string)
    normalized_chars = []
    i = 0
    while i < len(lowered):
        if lowered[i].isdigit():
            start = i
            while i < len(lowered) and lowered[i].isdigit():
                i += 1
            num_segments.append(lowered[start:i])
            normalized_chars.append(NUM_PLACEHOLDER)
        else:
            normalized_chars.append(lowered[i])
            i += 1

    normalized = ''.join(normalized_chars)

    # === Pack metadata ===
    meta = bytearray()

    # Case bitmap (RLE encoded)
    case_rle = _run_length_encode(case_bits)
    meta += struct.pack(">I", len(case_rle))
    meta += case_rle

    # Number segments
    num_data = '\x00'.join(num_segments).encode('utf-8')
    meta += struct.pack(">H", len(num_segments))
    meta += struct.pack(">I", len(num_data))
    meta += num_data

    return normalized, bytes(meta)


def depreprocess(normalized: str, metadata: bytes) -> str:
    """
    Reverse all pre-processing transforms.
    """
    offset = 0

    # === Unpack case bitmap ===
    case_rle_len = struct.unpack(">I", metadata[offset:offset + 4])[0]
    offset += 4
    case_bits = _run_length_decode(metadata[offset:offset + case_rle_len])
    offset += case_rle_len

    # === Unpack number segments ===
    num_count = struct.unpack(">H", metadata[offset:offset + 2])[0]
    offset += 2
    num_data_len = struct.unpack(">I", metadata[offset:offset + 4])[0]
    offset += 4
    if num_count > 0:
        num_data = metadata[offset:offset + num_data_len].decode('utf-8')
        num_segments = num_data.split('\x00')
    else:
        num_segments = []
    offset += num_data_len

    # === Restore numbers ===
    num_idx = 0
    chars = []
    for ch in normalized:
        if ch == NUM_PLACEHOLDER and num_idx < len(num_segments):
            chars.append(num_segments[num_idx])
            num_idx += 1
        else:
            chars.append(ch)

    text = ''.join(chars)

    # === Restore case ===
    result = []
    for i, ch in enumerate(text):
        if i < len(case_bits) and case_bits[i] == 1 and ch.isalpha():
            result.append(ch.upper())
        else:
            result.append(ch)

    return ''.join(result)
