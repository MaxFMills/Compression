"""
Notch Compressor — The orchestrator.

Routes data through the tiered compression pipeline:
  Tier 1: Tokenizer (text → token IDs)
  Tier 2: Static probability model + arithmetic coding
  Tier 3: Small model fallback (optional, for hard segments)

Produces a .notch file: a single compact payload that reconstructs the original.
"""

import struct
import time
from enum import IntFlag
from typing import Optional

from notch.tokenizer import (
    tokenize, detokenize, vocab_size, DEFAULT_ENCODING
)
from notch.context_model import encode_adaptive, decode_adaptive
from notch.lz_dedup import encode_lz, decode_lz
from notch.preprocess import preprocess, depreprocess


# .notch file format
MAGIC = b"NTCH"
VERSION = 1


class TierFlags(IntFlag):
    TIER1_TOKENIZER = 0x01
    TIER2_ARITHMETIC = 0x02
    TIER3_MODEL = 0x04
    RAW_BYTES = 0x08  # fallback for non-text data
    LZ_DEDUP = 0x10   # LZ deduplication pre-pass
    PREPROCESS = 0x20  # text pre-processing (case/number normalization)


class CompressionStats:
    def __init__(self):
        self.original_size = 0
        self.preprocess_size = 0
        self.preprocess_meta_size = 0
        self.tier1_size = 0
        self.lz_size = 0
        self.tier2_size = 0
        self.final_size = 0
        self.num_tokens = 0
        self.lz_refs = 0
        self.used_lz = False
        self.used_preprocess = False
        self.preprocess_time = 0.0
        self.tier1_time = 0.0
        self.lz_time = 0.0
        self.tier2_time = 0.0
        self.total_time = 0.0

    def report(self) -> str:
        lines = [
            "─── Notch Compression Stats ───",
            f"  Original:     {self.original_size:>10,} bytes",
        ]
        if self.used_preprocess:
            lines.append(f"  Pre-process:  {self.preprocess_size:>10,} bytes  (normalized text + {self.preprocess_meta_size:,}b metadata)")
        lines.append(f"  After Tier 1: {self.tier1_size:>10,} bytes  (tokenization, {self.num_tokens:,} tokens)")
        if self.used_lz:
            lines.append(f"  After LZ:     {self.lz_size:>10,} bytes  (dedup, {self.lz_refs:,} back-refs)")
        lines += [
            f"  After Tier 2: {self.tier2_size:>10,} bytes  (order-3 arithmetic coding)",
            f"  Final .notch: {self.final_size:>10,} bytes  (with header)",
            f"  ─────────────────────────────",
            f"  Ratio:        {self.original_size / max(self.final_size, 1):.2f}×",
            f"  Saved:        {(1 - self.final_size / max(self.original_size, 1)) * 100:.1f}%",
        ]
        if self.used_preprocess:
            lines.append(f"  Preproc time: {self.preprocess_time:.3f}s")
        lines.append(f"  Tier 1 time:  {self.tier1_time:.3f}s")
        if self.used_lz:
            lines.append(f"  LZ time:      {self.lz_time:.3f}s")
        lines += [
            f"  Tier 2 time:  {self.tier2_time:.3f}s",
            f"  Total time:   {self.total_time:.3f}s",
            "───────────────────────────────",
        ]
        return "\n".join(lines)


def _is_text(data: bytes) -> bool:
    """Heuristic: check if data is likely UTF-8 text."""
    try:
        data[:4096].decode("utf-8")
        # Check ratio of printable/whitespace characters
        sample = data[:4096]
        text_chars = sum(1 for b in sample if b >= 32 or b in (9, 10, 13))
        return text_chars / len(sample) > 0.85
    except (UnicodeDecodeError, ZeroDivisionError):
        return False


def _compress_text_core(input_bytes: bytes):
    """
    Core text compression: tokenize → remap → LZ/arithmetic.
    Returns (compressed_payload, mapping_bytes, num_tokens, num_symbols,
             used_lz, lz_size, lz_refs, lz_time, tier1_time, tier2_time).
    """
    t1_start = time.time()
    tokens, freq = tokenize(input_bytes)
    tier1_time = time.time() - t1_start

    # Remap to compact vocab
    unique_tokens = sorted(freq.keys())
    token_to_compact = {t: i for i, t in enumerate(unique_tokens)}
    compact_vocab_size = len(unique_tokens)
    compact_tokens = [token_to_compact[t] for t in tokens]

    # Path A: Direct arithmetic coding
    t2a_start = time.time()
    payload_a = encode_adaptive(compact_tokens, compact_vocab_size)
    t2a_time = time.time() - t2a_start

    # Path B: LZ dedup → byte-level arithmetic coding
    lz_start = time.time()
    lz_bytes, num_lits, num_refs = encode_lz(compact_tokens)
    lz_time_val = time.time() - lz_start

    t2b_start = time.time()
    payload_b = encode_adaptive(list(lz_bytes), 256)
    t2b_time = time.time() - t2b_start

    if len(payload_b) < len(payload_a):
        return (payload_b, compact_vocab_size, unique_tokens, len(tokens),
                len(lz_bytes), True, len(lz_bytes), num_refs, lz_time_val,
                tier1_time, t2b_time)
    else:
        return (payload_a, compact_vocab_size, unique_tokens, len(tokens),
                len(compact_tokens), False, 0, 0, 0.0,
                tier1_time, t2a_time)


def _build_mapping_bytes(compact_vocab_size, unique_tokens):
    mapping_bytes = struct.pack(">H", compact_vocab_size)
    for orig_token in unique_tokens:
        mapping_bytes += struct.pack(">I", orig_token)[1:]
    return mapping_bytes


def _build_notch_file(flags, original_size, num_tokens, num_symbols,
                      mapping_bytes, compressed_payload,
                      pp_metadata=None, pp_meta_compressed=None):
    header = bytearray()
    header += MAGIC
    header += struct.pack(">B", VERSION)
    header += struct.pack(">B", int(flags))
    header += struct.pack(">I", original_size)
    header += struct.pack(">I", num_tokens)
    header += struct.pack(">I", num_symbols)
    header += struct.pack(">I", len(mapping_bytes))
    header += struct.pack(">I", len(compressed_payload))
    if pp_metadata is not None:
        header += struct.pack(">I", len(pp_metadata))
        header += struct.pack(">I", len(pp_meta_compressed))
    header += mapping_bytes
    header += compressed_payload
    if pp_meta_compressed is not None:
        header += pp_meta_compressed
    return bytes(header)


def compress(data: bytes, use_tier3: bool = False) -> tuple[bytes, CompressionStats]:
    """
    Compress data through the tiered pipeline.
    Tries multiple strategies, picks smallest output.

    Returns (compressed_bytes, stats).
    """
    stats = CompressionStats()
    stats.original_size = len(data)
    total_start = time.time()

    is_text = _is_text(data)

    if is_text:
        # ── Strategy 1: Raw text → tokenize → compress ──
        flags_raw = TierFlags.TIER1_TOKENIZER | TierFlags.TIER2_ARITHMETIC
        (payload_raw, cvs_raw, ut_raw, ntok_raw, nsym_raw,
         used_lz_raw, lz_sz_raw, lz_refs_raw, lz_t_raw,
         t1_t_raw, t2_t_raw) = _compress_text_core(data)
        if used_lz_raw:
            flags_raw |= TierFlags.LZ_DEDUP
        mapping_raw = _build_mapping_bytes(cvs_raw, ut_raw)
        result_raw = _build_notch_file(
            flags_raw, len(data), ntok_raw, nsym_raw,
            mapping_raw, payload_raw)

        # ── Strategy 2: Preprocess → tokenize → compress ──
        pp_start = time.time()
        text = data.decode('utf-8', errors='replace')
        normalized, pp_metadata = preprocess(text)
        normalized_bytes = normalized.encode('utf-8')
        pp_time = time.time() - pp_start

        flags_pp = TierFlags.TIER1_TOKENIZER | TierFlags.TIER2_ARITHMETIC | TierFlags.PREPROCESS
        (payload_pp, cvs_pp, ut_pp, ntok_pp, nsym_pp,
         used_lz_pp, lz_sz_pp, lz_refs_pp, lz_t_pp,
         t1_t_pp, t2_t_pp) = _compress_text_core(normalized_bytes)
        if used_lz_pp:
            flags_pp |= TierFlags.LZ_DEDUP
        mapping_pp = _build_mapping_bytes(cvs_pp, ut_pp)
        pp_meta_compressed = encode_adaptive(list(pp_metadata), 256)
        result_pp = _build_notch_file(
            flags_pp, len(data), ntok_pp, nsym_pp,
            mapping_pp, payload_pp, pp_metadata, pp_meta_compressed)

        # ── Strategy 3: Neural model (Tier 3) — if requested ──
        result_neural = None
        if use_tier3:
            try:
                from notch.neural_model import encode_neural, HAS_TORCH
                if HAS_TORCH:
                    t3_start = time.time()
                    text_for_model = data.decode('utf-8', errors='replace')
                    neural_payload, neural_token_ids = encode_neural(text_for_model)
                    t3_time = time.time() - t3_start

                    # Build neural .notch file
                    flags_neural = TierFlags.TIER3_MODEL
                    n_header = bytearray()
                    n_header += MAGIC
                    n_header += struct.pack(">B", VERSION)
                    n_header += struct.pack(">B", int(flags_neural))
                    n_header += struct.pack(">I", len(data))
                    n_header += struct.pack(">I", len(neural_token_ids))
                    n_header += struct.pack(">I", len(neural_payload))
                    n_header += neural_payload
                    result_neural = bytes(n_header)
            except Exception as e:
                print(f"  Tier 3 failed: {e}", file=sys.stderr)

        # ── Pick the smallest result ──
        candidates = [("raw", result_raw), ("preprocess", result_pp)]
        if result_neural is not None:
            candidates.append(("neural", result_neural))

        best_name, result = min(candidates, key=lambda x: len(x[1]))

        if best_name == "neural":
            stats.num_tokens = len(neural_token_ids)
            stats.tier1_size = len(neural_token_ids) * 2
            stats.tier2_size = len(neural_payload)
            stats.tier2_time = t3_time
        elif best_name == "preprocess":
            stats.used_preprocess = True
            stats.preprocess_size = len(normalized_bytes)
            stats.preprocess_meta_size = len(pp_metadata)
            stats.preprocess_time = pp_time
            stats.num_tokens = ntok_pp
            stats.tier1_size = int(ntok_pp * 2.0)
            stats.tier2_size = len(payload_pp)
            stats.tier1_time = t1_t_pp
            stats.tier2_time = t2_t_pp
            if used_lz_pp:
                stats.used_lz = True
                stats.lz_size = lz_sz_pp
                stats.lz_refs = lz_refs_pp
                stats.lz_time = lz_t_pp
        else:
            stats.num_tokens = ntok_raw
            stats.tier1_size = int(ntok_raw * 2.0)
            stats.tier2_size = len(payload_raw)
            stats.tier1_time = t1_t_raw
            stats.tier2_time = t2_t_raw
            if used_lz_raw:
                stats.used_lz = True
                stats.lz_size = lz_sz_raw
                stats.lz_refs = lz_refs_raw
                stats.lz_time = lz_t_raw

    else:
        # Non-text fallback: raw bytes through arithmetic coder
        flags = TierFlags.RAW_BYTES | TierFlags.TIER2_ARITHMETIC

        t1_start = time.time()
        freq = {}
        for b in data:
            freq[b] = freq.get(b, 0) + 1
        stats.tier1_time = time.time() - t1_start
        stats.tier1_size = len(data)
        stats.num_tokens = len(data)

        t2_start = time.time()
        compressed_payload = encode_adaptive(list(data), 256)
        stats.tier2_time = time.time() - t2_start
        stats.tier2_size = len(compressed_payload)

        header = bytearray()
        header += MAGIC
        header += struct.pack(">B", VERSION)
        header += struct.pack(">B", int(flags))
        header += struct.pack(">I", len(data))
        header += struct.pack(">I", len(data))            # "num tokens" = num bytes
        header += struct.pack(">I", len(data))             # num symbols = num bytes
        mapping_bytes = b''  # no mapping needed for raw bytes
        header += struct.pack(">I", len(mapping_bytes))
        header += struct.pack(">I", len(compressed_payload))
        header += mapping_bytes
        header += compressed_payload

        result = bytes(header)

    stats.final_size = len(result)
    stats.total_time = time.time() - total_start
    return result, stats


def decompress(data: bytes) -> bytes:
    """Decompress a .notch file back to original data."""
    # Parse header
    offset = 0
    magic = data[offset:offset + 4]
    if magic != MAGIC:
        raise ValueError(f"Not a .notch file (magic: {magic})")
    offset += 4

    version = struct.unpack(">B", data[offset:offset + 1])[0]
    offset += 1
    if version != VERSION:
        raise ValueError(f"Unsupported .notch version: {version}")

    flags = TierFlags(struct.unpack(">B", data[offset:offset + 1])[0])
    offset += 1

    original_size = struct.unpack(">I", data[offset:offset + 4])[0]
    offset += 4

    # Tier 3 (neural model) has a different header format
    if TierFlags.TIER3_MODEL in flags:
        num_tokens = struct.unpack(">I", data[offset:offset + 4])[0]
        offset += 4
        payload_size = struct.unpack(">I", data[offset:offset + 4])[0]
        offset += 4
        compressed_payload = data[offset:offset + payload_size]
        from notch.neural_model import decode_neural
        text = decode_neural(compressed_payload, num_tokens)
        return text.encode('utf-8')

    num_tokens = struct.unpack(">I", data[offset:offset + 4])[0]
    offset += 4

    num_symbols = struct.unpack(">I", data[offset:offset + 4])[0]
    offset += 4

    mapping_size = struct.unpack(">I", data[offset:offset + 4])[0]
    offset += 4

    payload_size = struct.unpack(">I", data[offset:offset + 4])[0]
    offset += 4

    # Read preprocessing metadata sizes (if PREPROCESS flag set)
    pp_meta_raw_size = 0
    pp_meta_comp_size = 0
    if TierFlags.PREPROCESS in flags:
        pp_meta_raw_size = struct.unpack(">I", data[offset:offset + 4])[0]
        offset += 4
        pp_meta_comp_size = struct.unpack(">I", data[offset:offset + 4])[0]
        offset += 4

    # Read token mapping (if present)
    compact_to_token = None
    compact_vocab_size = 0
    if mapping_size > 0:
        compact_vocab_size = struct.unpack(">H", data[offset:offset + 2])[0]
        compact_to_token = []
        for i in range(compact_vocab_size):
            orig = struct.unpack(">I", b"\x00" + data[offset + 2 + i*3:offset + 2 + i*3 + 3])[0]
            compact_to_token.append(orig)
    offset += mapping_size

    # Read compressed payload
    compressed_payload = data[offset:offset + payload_size]
    offset += payload_size

    # Read preprocessing metadata (if present)
    pp_metadata = None
    if TierFlags.PREPROCESS in flags and pp_meta_comp_size > 0:
        pp_meta_compressed = data[offset:offset + pp_meta_comp_size]
        pp_metadata = bytes(decode_adaptive(pp_meta_compressed, 256, pp_meta_raw_size))
        offset += pp_meta_comp_size

    if TierFlags.RAW_BYTES in flags:
        # Non-text: adaptive arithmetic decode to raw bytes
        symbols = decode_adaptive(compressed_payload, 256, num_symbols)
        return bytes(symbols)
    else:
        if TierFlags.LZ_DEDUP in flags:
            # LZ path: arithmetic decode bytes → LZ decode → compact tokens
            lz_bytes = decode_adaptive(compressed_payload, 256, num_symbols)
            compact_tokens = decode_lz(bytes(lz_bytes))
        else:
            # Direct path: arithmetic decode compact tokens
            compact_tokens = decode_adaptive(
                compressed_payload, compact_vocab_size, num_symbols
            )
        tokens = [compact_to_token[c] for c in compact_tokens]
        text = detokenize(tokens).decode('utf-8', errors='replace')

        # Reverse preprocessing if applied
        if pp_metadata is not None:
            text = depreprocess(text, pp_metadata)

        return text.encode('utf-8')
