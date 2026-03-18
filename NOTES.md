# Notch Compression — Project Notes

## The Idea

Inspired by The Hitchhiker's Guide to the Galaxy: the entire Guide is stored as a single notch on a rod. A fraction, measured precisely enough, reconstructs the whole book. The rod is the shared model. The notch is the residual.

We explored whether this concept could work digitally, and built a working compressor around it.

## What We Built

### Architecture: Tiered Compression

The compressor tries multiple strategies and picks the smallest output automatically.

**Tier 1 — Tokenization (instant)**
- Uses tiktoken (GPT-4's tokenizer) as a learned codebook
- Text → token IDs, ~2-3× compression for free
- The tokenizer already captures common letter patterns, words, and subwords

**Tier 1.5 — LZ Deduplication (instant)**
- LZ77-style substring matching on the token stream
- Catches repeated phrases, paragraphs, and boilerplate
- Tries both with/without LZ, picks smaller

**Tier 2 — Order-3 Adaptive Arithmetic Coding (fast)**
- Predicts the next token based on the previous 3 tokens
- Falls back gracefully: order-3 → order-2 → order-1 → order-0
- Adaptive model builds itself — no frequency tables stored in output
- Both encoder and decoder maintain identical state

**Tier 3 — Neural Model Compression (slow, powerful)**
- Uses distilgpt2 (82M parameter transformer) to predict next token
- Model's probability distribution drives arithmetic coding
- Predictable tokens cost fractions of a bit; surprises cost more
- The model IS the rod. The compressed output IS the notch.

**Pre-processing (optional, auto-selected)**
- Case normalization: lowercase everything, store case as compact RLE bitmap
- Number extraction: replace digit sequences with placeholders, store separately
- Only used when it actually reduces total output size

### Results

| Method          | 95KB repetitive text | 1.9KB unique text |
|-----------------|---------------------|--------------------|
| gzip            | 2,717 B (35×)       | ~750 B (2.5×)      |
| Notch (Tier 1+2)| 2,959 B (32×)       | 915 B (2.1×)       |
| Notch + Tier 3  | not tested (slow)    | **366 B (5.2×)**   |

- Tier 3 beat gzip by 2× on the small file
- Tiers 1+2 came within 7% of gzip on the large repetitive file
- All round-trips verified bit-perfect

### Files

```
notch/
├── __init__.py          # Package
├── __main__.py          # CLI: compress / decompress / info
├── arithmetic.py        # Core arithmetic coder (encode/decode)
├── context_model.py     # Adaptive order-3 context model
├── compressor.py        # Orchestrator — tries all strategies, picks smallest
├── lz_dedup.py          # LZ77-style deduplication on token streams
├── neural_model.py      # Tier 3: distilgpt2 predictions + arithmetic coding
├── preprocess.py        # Case/number normalization (reversible)
└── tokenizer.py         # tiktoken wrapper
```

### Usage

```bash
pip install tiktoken numpy tqdm

# Basic compression (Tiers 1+2, fast)
python -m notch compress input.txt -o output.notch --stats

# With neural model (Tier 3, slow but powerful)
pip install transformers torch
python -m notch compress input.txt -o output.notch --tier3 --stats

# Decompress
python -m notch decompress output.notch -o restored.txt

# Inspect
python -m notch info output.notch
```

## What We Explored But Didn't Build

### Audio as a Storage Medium
- A 1-minute 44.1kHz/16-bit WAV holds ~86KB of raw data
- Frequency encoding is limited by time-bandwidth uncertainty (Δf × Δt ≈ 1)
- Multi-frequency OFDM gives ~65KB/sec but is worse than raw samples
- Audio is a valid container but doesn't add compression — it's just a different envelope

### Phonetic Pre-processing
- Replacing C with K/S, CH with a single char, etc.
- Rejected: the tokenizer already handles this at a higher level
- Character-level tricks are redundant when you operate on tokens

### Claude Self-Compression Experiment
- Manually identified 19 unique sentences in the test file
- Encoded as dictionary + sequence of single-char codes
- Result: 4,908 bytes (19.5×) — worse than algorithmic compression
- Key insight: if the decoder shares the model (another LLM), the dictionary is free
- This is exactly what Tier 3 does algorithmically

## What Could Be Done Next

### Performance
- **Batch inference for Tier 3**: Feed multiple tokens at once instead of one-by-one. Could use KV-cache to avoid recomputing context. Would make Tier 3 10-50× faster.
- **Quantized model**: Use a 4-bit quantized distilgpt2 for faster CPU inference
- **Bigger model = better compression**: GPT-2 medium/large would compress better (better predictions), at the cost of speed. The tradeoff is tunable.

### Compression Quality
- **Context mixing**: Blend predictions from multiple models (order-3, neural, LZ) weighted by confidence. This is how cmix (the world's best compressor) works.
- **Longer context**: distilgpt2 has 1024-token context. A model with 8K+ context would predict better on long documents.
- **Fine-tuned model**: Fine-tune on a domain (legal, medical, code) for domain-specific compression. A model that "knows" legal language compresses legal docs better.

### Non-Text File Types
- **Code**: Plug in StarCoder or CodeGen as the Tier 3 model. Same arithmetic coding pipeline.
- **Images**: Use a vision transformer's predictions to arithmetic-code pixel values. Research-stage but the architecture is identical.
- **Audio**: Use Encodec or SoundStream predictions. Same pipeline.
- **Universal**: Train a foundation model on mixed data types — the ultimate "rod."

### The Hitchhiker's Guide Dream
The perfect version: a single, universal predictive model (the rod) that understands all data types. Compress anything by arithmetic-coding the corrections to the model's predictions. The better the model, the smaller the notch. The limit is the data's true entropy — the irreducible information content that no model can predict.

We're not there yet. But the architecture is right, and the pieces exist.
