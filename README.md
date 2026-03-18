# Notch — Hitchhiker's Guide Compression

A tiered compression system inspired by The Hitchhiker's Guide to the Galaxy: encode any data as a single "notch" — a compact numerical value that reconstructs the original.

## How It Works

Three tiers, from fast to powerful:

1. **Tokenizer Compression** — Uses an LLM tokenizer (tiktoken) as a learned codebook. Text maps to token IDs, which are denser than raw characters. ~2-3× compression, instant.

2. **Static Probability Table + Arithmetic Coding** — Pre-computed token frequency table drives an arithmetic coder. Gets most of the LLM's compression benefit at gzip-like speed. ~2-4× additional compression, milliseconds.

3. **Small Model Fallback** — A 125M parameter transformer predicts hard-to-compress segments. Only invoked where Tier 2 underperforms. Surgical, not brute-force.

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Compress a file
python -m notch compress input.txt -o output.notch

# Decompress
python -m notch decompress output.notch -o restored.txt

# Show compression stats
python -m notch compress input.txt -o output.notch --stats
```

## The Notch Format

A `.notch` file contains:
- A small header (format version, tier flags, original size)
- The compressed payload (the "notch value")

The entire payload is a single numerical value that, combined with the shared model (tokenizer + probability table), reconstructs the original data.
