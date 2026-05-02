import argparse
import json
import os
import random

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, processors, decoders
from tqdm import tqdm


BOS = "<bos>"
EOS = "<eos>"
PAD = "<pad>"
UNK = "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


def load_svgs(jsonl_path: str) -> list[str]:
    svgs = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                svg = obj.get("svg", "")
                if svg:
                    svgs.append(svg)
            except json.JSONDecodeError:
                pass
    return svgs


def train_tokenizer(svgs: list[str], vocab_size: int) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=UNK))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,
        show_progress=True,
    )
    tokenizer.train_from_iterator(svgs, trainer=trainer)

    bos_id = tokenizer.token_to_id(BOS)
    eos_id = tokenizer.token_to_id(EOS)
    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{BOS}:0 $A:0 {EOS}:0",
        special_tokens=[(BOS, bos_id), (EOS, eos_id)],
    )
    return tokenizer


def tokenize_split(svgs: list[str], tokenizer: Tokenizer, desc: str) -> np.ndarray:
    all_ids = []
    for svg in tqdm(svgs, desc=f"  Tokenizing {desc}", unit="svg"):
        enc = tokenizer.encode(svg)
        all_ids.extend(enc.ids)
    arr = np.array(all_ids, dtype=np.uint16)
    return arr


def main():
    parser = argparse.ArgumentParser(description="Train BPE tokenizer and create binary splits")
    parser.add_argument("--input_file", default="data/processed/all_svgs.jsonl",
                        help="Cleaned JSONL file from preprocess.py")
    parser.add_argument("--output_dir", default="data/tokenized",
                        help="Directory to save tokenizer and binary splits")
    parser.add_argument("--vocab_size", type=int, default=4096,
                        help="BPE vocabulary size (default: 4096)")
    parser.add_argument("--train_frac", type=float, default=0.98,
                        help="Fraction of SVGs for training (default: 0.98)")
    parser.add_argument("--val_frac", type=float, default=0.01,
                        help="Fraction of SVGs for validation (default: 0.01)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"Loading SVGs from {args.input_file} ...")
    svgs = load_svgs(args.input_file)
    print(f"  Total SVGs: {len(svgs):,}")

    random.shuffle(svgs)
    n = len(svgs)
    n_train = int(n * args.train_frac)
    n_val = int(n * args.val_frac)
    n_test = n - n_train - n_val

    train_svgs = svgs[:n_train]
    val_svgs = svgs[n_train : n_train + n_val]
    test_svgs = svgs[n_train + n_val :]

    print(f"  Split: train={n_train:,}  val={n_val:,}  test={n_test:,}")

    print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size}) ...")
    tokenizer = train_tokenizer(train_svgs, args.vocab_size)
    tok_path = os.path.join(args.output_dir, "tokenizer.json")
    tokenizer.save(tok_path)
    print(f"  Saved tokenizer → {tok_path}")
    print(f"  Actual vocab size: {tokenizer.get_vocab_size()}")

    special = {
        "bos_id": tokenizer.token_to_id(BOS),
        "eos_id": tokenizer.token_to_id(EOS),
        "pad_id": tokenizer.token_to_id(PAD),
        "unk_id": tokenizer.token_to_id(UNK),
        "vocab_size": tokenizer.get_vocab_size(),
    }
    with open(os.path.join(args.output_dir, "special_tokens.json"), "w") as f:
        json.dump(special, f, indent=2)

    print("\nTokenizing splits ...")
    splits = {"train": train_svgs, "val": val_svgs, "test": test_svgs}
    token_counts = {}
    for split_name, split_svgs in splits.items():
        arr = tokenize_split(split_svgs, tokenizer, split_name)
        out_path = os.path.join(args.output_dir, f"{split_name}.bin")
        arr.tofile(out_path)
        token_counts[split_name] = len(arr)
        size_mb = arr.nbytes / 1e6
        print(f"  {split_name}: {len(arr):,} tokens  ({size_mb:.1f} MB) → {out_path}")

    stats = {
        "vocab_size": tokenizer.get_vocab_size(),
        "n_svgs": {"train": n_train, "val": n_val, "test": n_test},
        "n_tokens": token_counts,
        **special,
    }
    stats_path = os.path.join(args.output_dir, "split_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nSplit stats saved → {stats_path}")
    print(f"\nTotal training tokens: {token_counts['train']:,}")
    if token_counts["train"] < 100_000_000:
        print("  WARNING: fewer than 100M training tokens.")
        print("  Add more data (--with_emoji flag in download.py) to reach the 100M target.")


if __name__ == "__main__":
    main()
