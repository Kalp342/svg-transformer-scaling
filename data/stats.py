import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from tokenizers import Tokenizer
from tqdm import tqdm


def load_bin(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint16)


def seq_lengths_from_jsonl(jsonl_path: str, tokenizer: Tokenizer) -> list[int]:
    lengths = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in tqdm(f, desc="Computing lengths", unit="svg"):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                svg = obj.get("svg", "")
                if svg:
                    enc = tokenizer.encode(svg)
                    lengths.append(len(enc.ids))
            except Exception:
                pass
    return lengths


def main():
    parser = argparse.ArgumentParser(description="Dataset statistics")
    parser.add_argument("--data_dir", default="data/tokenized",
                        help="Directory with train.bin, val.bin, tokenizer.json")
    parser.add_argument("--processed_file", default="data/processed/all_svgs.jsonl",
                        help="Cleaned JSONL for per-SVG length histogram")
    parser.add_argument("--output_dir", default="plots", help="Where to save the histogram")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    stats_path = os.path.join(args.data_dir, "split_stats.json")
    with open(stats_path) as f:
        stats = json.load(f)

    print("=" * 50)
    print("DATASET STATISTICS")
    print("=" * 50)
    print(f"Vocabulary size : {stats['vocab_size']:,}")
    print()
    print("SVG counts:")
    for split, n in stats["n_svgs"].items():
        print(f"  {split:5s}: {n:,}")
    print()
    print("Token counts:")
    for split, n in stats["n_tokens"].items():
        size_mb = n * 2 / 1e6
        print(f"  {split:5s}: {n:,}  ({size_mb:.1f} MB)")

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    if os.path.exists(tok_path) and os.path.exists(args.processed_file):
        print("\nComputing sequence length distribution ...")
        tokenizer = Tokenizer.from_file(tok_path)
        lengths = seq_lengths_from_jsonl(args.processed_file, tokenizer)
        lengths = np.array(lengths)

        print(f"\nSequence lengths (tokens):")
        print(f"  min    : {lengths.min():,}")
        print(f"  median : {np.median(lengths):.0f}")
        print(f"  mean   : {lengths.mean():.1f}")
        print(f"  p95    : {np.percentile(lengths, 95):.0f}")
        print(f"  max    : {lengths.max():,}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(lengths, bins=100, color="steelblue", edgecolor="white", linewidth=0.3)
        ax.set_xlabel("Sequence length (tokens)", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title("SVG Sequence Length Distribution", fontsize=13)
        ax.axvline(np.median(lengths), color="red", linestyle="--", label=f"Median={np.median(lengths):.0f}")
        ax.axvline(512, color="orange", linestyle=":", label="512-token cutoff")
        ax.legend()
        plt.tight_layout()
        hist_path = os.path.join(args.output_dir, "seq_length_histogram.png")
        fig.savefig(hist_path, dpi=150)
        print(f"\nHistogram saved → {hist_path}")
    else:
        print("\n(Skipping length histogram — processed JSONL not found.)")


if __name__ == "__main__":
    main()
