"""
Arithmetic coder: encodes a sequence of symbols into a single number
given a probability distribution over symbols at each step.

This is the core of the "notch" — the single value that encodes the data.
"""

import struct
from typing import List, Dict, Tuple


# Precision constants for integer arithmetic coding
PRECISION = 32
WHOLE = 1 << PRECISION          # 2^32
HALF = WHOLE >> 1               # 2^31
QUARTER = WHOLE >> 2            # 2^30
THREE_QUARTER = HALF + QUARTER  # 3 * 2^30


class ArithmeticEncoder:
    """Encodes symbols into a compressed byte stream using arithmetic coding."""

    def __init__(self):
        self.low = 0
        self.high = WHOLE - 1
        self.pending_bits = 0
        self.output_bits: List[int] = []

    def _output_bit(self, bit: int):
        self.output_bits.append(bit)
        while self.pending_bits > 0:
            self.output_bits.append(1 - bit)
            self.pending_bits -= 1

    def encode_symbol(self, cum_freq: List[int], symbol: int, total: int):
        """
        Encode a single symbol given cumulative frequencies.

        cum_freq: cumulative frequency array where cum_freq[i] = sum of freq[0..i-1]
                  cum_freq[0] = 0, cum_freq[n] = total
        symbol: the symbol index to encode
        total: total frequency count
        """
        range_size = self.high - self.low + 1
        self.high = self.low + (range_size * cum_freq[symbol + 1]) // total - 1
        self.low = self.low + (range_size * cum_freq[symbol]) // total

        while True:
            if self.high < HALF:
                self._output_bit(0)
            elif self.low >= HALF:
                self._output_bit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTER:
                self.pending_bits += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1

    def finish(self) -> bytes:
        """Flush remaining state and return compressed bytes."""
        self.pending_bits += 1
        if self.low < QUARTER:
            self._output_bit(0)
        else:
            self._output_bit(1)

        # Pack bits into bytes
        # Pad to byte boundary
        while len(self.output_bits) % 8 != 0:
            self.output_bits.append(0)

        result = bytearray()
        for i in range(0, len(self.output_bits), 8):
            byte = 0
            for j in range(8):
                byte = (byte << 1) | self.output_bits[i + j]
            result.append(byte)

        return bytes(result)


class ArithmeticDecoder:
    """Decodes a compressed byte stream back into symbols."""

    def __init__(self, data: bytes):
        self.data = data
        self.bit_pos = 0
        self.low = 0
        self.high = WHOLE - 1
        self.value = 0

        # Read initial bits into value
        for _ in range(PRECISION):
            self.value = (self.value << 1) | self._read_bit()

    def _read_bit(self) -> int:
        if self.bit_pos >= len(self.data) * 8:
            return 0
        byte_idx = self.bit_pos // 8
        bit_idx = 7 - (self.bit_pos % 8)
        self.bit_pos += 1
        return (self.data[byte_idx] >> bit_idx) & 1

    def decode_symbol(self, cum_freq: List[int], total: int) -> int:
        """
        Decode one symbol given cumulative frequencies.
        Returns the symbol index.
        """
        range_size = self.high - self.low + 1
        scaled_value = ((self.value - self.low + 1) * total - 1) // range_size

        # Binary search for the symbol
        symbol = 0
        for i in range(len(cum_freq) - 1):
            if cum_freq[i + 1] > scaled_value:
                symbol = i
                break

        # Update range
        self.high = self.low + (range_size * cum_freq[symbol + 1]) // total - 1
        self.low = self.low + (range_size * cum_freq[symbol]) // total

        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.value -= HALF
            elif self.low >= QUARTER and self.high < THREE_QUARTER:
                self.low -= QUARTER
                self.high -= QUARTER
                self.value -= QUARTER
            else:
                break
            self.low <<= 1
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._read_bit()

        return symbol


def build_cumulative_freq(freq: Dict[int, int], vocab_size: int) -> Tuple[List[int], int]:
    """
    Build cumulative frequency table from frequency dict.
    Returns (cumulative_freq_array, total).
    Every symbol gets at least count 1 to avoid zero-probability issues.
    """
    counts = [freq.get(i, 0) + 1 for i in range(vocab_size)]  # +1 smoothing
    total = sum(counts)
    cum_freq = [0] * (vocab_size + 1)
    for i in range(vocab_size):
        cum_freq[i + 1] = cum_freq[i] + counts[i]
    return cum_freq, total
