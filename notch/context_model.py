"""
Adaptive Context Model for Arithmetic Coding.

Uses order-3 (4-gram), order-2 (trigram), order-1 (bigram), and order-0
(unigram) context models that build up as they process tokens. Both
encoder and decoder maintain identical state, so NO model data needs
to be stored in the compressed output.

Falls back gracefully: order-3 → order-2 → order-1 → order-0 based on
how much data has been seen for each context.
"""

from typing import List, Tuple
from notch.arithmetic import ArithmeticEncoder, ArithmeticDecoder

# Minimum observations (beyond uniform prior) before trusting a context
ORDER3_THRESHOLD = 2
ORDER2_THRESHOLD = 3
ORDER1_THRESHOLD = 3


class AdaptiveContextModel:
    """
    Order-3 adaptive model with order-2, order-1, and order-0 fallbacks.

    Contexts:
      order-3: (t-3, t-2, t-1) → predicts next
      order-2: (t-2, t-1) → predicts next
      order-1: (t-1,) → predicts next
      order-0: global frequencies
    """

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        # Order-0: global counts. Uniform prior.
        self.order0 = [1] * vocab_size
        self.order0_total = vocab_size
        # Order-1: keyed by single token
        self.order1 = {}
        self.order1_totals = {}
        # Order-2: keyed by (token, token) tuple
        self.order2 = {}
        self.order2_totals = {}
        # Order-3: keyed by (token, token, token) tuple
        self.order3 = {}
        self.order3_totals = {}

    def get_distribution(self, ctx1: int, ctx2: int, ctx3: int) -> Tuple[List[int], int]:
        """
        Get cumulative frequency distribution.
        ctx1 = token at position -3, ctx2 = t-2, ctx3 = t-1.

        Tries order-3 first, falls back through order-2, order-1, order-0.
        """
        ctx3_key = (ctx1, ctx2, ctx3)
        ctx2_key = (ctx2, ctx3)

        if ctx3_key in self.order3 and self.order3_totals[ctx3_key] >= ORDER3_THRESHOLD + self.vocab_size:
            counts = self.order3[ctx3_key]
            total = self.order3_totals[ctx3_key]
        elif ctx2_key in self.order2 and self.order2_totals[ctx2_key] >= ORDER2_THRESHOLD + self.vocab_size:
            counts = self.order2[ctx2_key]
            total = self.order2_totals[ctx2_key]
        elif ctx3 in self.order1 and self.order1_totals[ctx3] >= ORDER1_THRESHOLD + self.vocab_size:
            counts = self.order1[ctx3]
            total = self.order1_totals[ctx3]
        else:
            counts = self.order0
            total = self.order0_total

        # Build cumulative frequencies
        cum_freq = [0] * (self.vocab_size + 1)
        for i in range(self.vocab_size):
            cum_freq[i + 1] = cum_freq[i] + counts[i]

        return cum_freq, total

    def update(self, ctx1: int, ctx2: int, ctx3: int, symbol: int):
        """Update all model orders after observing symbol."""
        # Order-0
        self.order0[symbol] += 1
        self.order0_total += 1

        # Order-1
        if ctx3 not in self.order1:
            self.order1[ctx3] = [1] * self.vocab_size
            self.order1_totals[ctx3] = self.vocab_size
        self.order1[ctx3][symbol] += 1
        self.order1_totals[ctx3] += 1

        # Order-2
        ctx2_key = (ctx2, ctx3)
        if ctx2_key not in self.order2:
            self.order2[ctx2_key] = [1] * self.vocab_size
            self.order2_totals[ctx2_key] = self.vocab_size
        self.order2[ctx2_key][symbol] += 1
        self.order2_totals[ctx2_key] += 1

        # Order-3
        ctx3_key = (ctx1, ctx2, ctx3)
        if ctx3_key not in self.order3:
            self.order3[ctx3_key] = [1] * self.vocab_size
            self.order3_totals[ctx3_key] = self.vocab_size
        self.order3[ctx3_key][symbol] += 1
        self.order3_totals[ctx3_key] += 1


def encode_adaptive(tokens: List[int], vocab_size: int) -> bytes:
    """
    Encode tokens using order-3 adaptive context model.
    No frequency table needed — model builds itself.
    """
    model = AdaptiveContextModel(vocab_size)
    encoder = ArithmeticEncoder()

    ctx1 = 0  # three positions back
    ctx2 = 0  # two positions back
    ctx3 = 0  # one position back
    for token in tokens:
        cum_freq, total = model.get_distribution(ctx1, ctx2, ctx3)
        encoder.encode_symbol(cum_freq, token, total)
        model.update(ctx1, ctx2, ctx3, token)
        ctx1 = ctx2
        ctx2 = ctx3
        ctx3 = token

    return encoder.finish()


def decode_adaptive(data: bytes, vocab_size: int, num_tokens: int) -> List[int]:
    """
    Decode tokens using order-3 adaptive context model.
    Builds the same model as the encoder, producing identical predictions.
    """
    model = AdaptiveContextModel(vocab_size)
    decoder = ArithmeticDecoder(data)

    tokens = []
    ctx1 = 0
    ctx2 = 0
    ctx3 = 0
    for _ in range(num_tokens):
        cum_freq, total = model.get_distribution(ctx1, ctx2, ctx3)
        symbol = decoder.decode_symbol(cum_freq, total)
        tokens.append(symbol)
        model.update(ctx1, ctx2, ctx3, symbol)
        ctx1 = ctx2
        ctx2 = ctx3
        ctx3 = symbol

    return tokens
