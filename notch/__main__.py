"""
CLI entry point for Notch compression.

Usage:
    python -m notch compress input.txt -o output.notch [--stats]
    python -m notch decompress output.notch -o restored.txt
    python -m notch info output.notch
"""

import argparse
import sys
import os

from notch.compressor import compress, decompress


def cmd_compress(args):
    with open(args.input, "rb") as f:
        data = f.read()

    compressed, stats = compress(data, use_tier3=args.tier3)

    output = args.output or args.input + ".notch"
    with open(output, "wb") as f:
        f.write(compressed)

    if args.stats:
        print(stats.report())
    else:
        ratio = len(data) / max(len(compressed), 1)
        print(f"{args.input} ({len(data):,} bytes) → {output} ({len(compressed):,} bytes) [{ratio:.2f}×]")


def cmd_decompress(args):
    with open(args.input, "rb") as f:
        data = f.read()

    restored = decompress(data)

    output = args.output or args.input.replace(".notch", ".restored")
    with open(output, "wb") as f:
        f.write(restored)

    print(f"{args.input} ({len(data):,} bytes) → {output} ({len(restored):,} bytes)")


def cmd_info(args):
    import struct
    with open(args.input, "rb") as f:
        data = f.read()

    magic = data[0:4]
    if magic != b"NTCH":
        print(f"Not a .notch file")
        sys.exit(1)

    version = data[4]
    flags = data[5]
    original_size = struct.unpack(">I", data[6:10])[0]
    num_tokens = struct.unpack(">I", data[10:14])[0]
    num_symbols = struct.unpack(">I", data[14:18])[0]
    mapping_size = struct.unpack(">I", data[18:22])[0]
    payload_size = struct.unpack(">I", data[22:26])[0]

    is_text = bool(flags & 0x01)
    has_arith = bool(flags & 0x02)
    has_lz = bool(flags & 0x10)

    print(f"─── Notch File Info ───")
    print(f"  Version:        {version}")
    print(f"  Data type:      {'text' if is_text else 'binary'}")
    print(f"  LZ dedup:       {'yes' if has_lz else 'no'}")
    print(f"  Original size:  {original_size:,} bytes")
    print(f"  Tokens:         {num_tokens:,}")
    print(f"  Symbols:        {num_symbols:,}")
    print(f"  Token mapping:  {mapping_size:,} bytes")
    print(f"  Payload:        {payload_size:,} bytes")
    print(f"  .notch size:    {len(data):,} bytes")
    print(f"  Ratio:          {original_size / max(len(data), 1):.2f}×")
    print(f"───────────────────────")


def main():
    parser = argparse.ArgumentParser(
        prog="notch",
        description="Notch — Hitchhiker's Guide Compression"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # compress
    p_compress = subparsers.add_parser("compress", help="Compress a file into a .notch")
    p_compress.add_argument("input", help="Input file to compress")
    p_compress.add_argument("-o", "--output", help="Output .notch file")
    p_compress.add_argument("--stats", action="store_true", help="Show detailed stats")
    p_compress.add_argument("--tier3", action="store_true", help="Enable neural model (requires torch + transformers)")
    p_compress.set_defaults(func=cmd_compress)

    # decompress
    p_decompress = subparsers.add_parser("decompress", help="Decompress a .notch file")
    p_decompress.add_argument("input", help="Input .notch file")
    p_decompress.add_argument("-o", "--output", help="Output restored file")
    p_decompress.set_defaults(func=cmd_decompress)

    # info
    p_info = subparsers.add_parser("info", help="Show .notch file details")
    p_info.add_argument("input", help=".notch file to inspect")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
