import argparse
import json
import os

from datasets import load_dataset
from tqdm import tqdm


DATASETS = {
    "primary": "starvector/svg-icons-simple",
    "emoji": "starvector/svg-emoji-simple",
}

SVG_COLUMN = {
    "starvector/svg-icons-simple": "svg",
    "starvector/svg-emoji-simple": "svg",
    "starvector/svg-fonts-simple": "svg",
    "starvector/svg-stack-simple": "svg",
    "umuthopeyildirim/svgen-500k": "svg_code",
}


def download_one(dataset_name: str, output_dir: str, max_samples: int = None) -> str:
    print(f"\n{'='*60}")
    print(f"Downloading: {dataset_name}")
    print(f"{'='*60}")

    ds = load_dataset(dataset_name, split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    svg_col = SVG_COLUMN.get(dataset_name)
    if svg_col is None or svg_col not in ds.column_names:
        for candidate in ["svg", "svg_code", "svg_simplified", "image", "text"]:
            if candidate in ds.column_names:
                svg_col = candidate
                break
    if svg_col is None:
        raise ValueError(f"No SVG column found in {dataset_name}. Columns: {ds.column_names}")

    print(f"  Total rows : {len(ds)}")
    print(f"  SVG column : {svg_col}")

    safe_name = dataset_name.replace("/", "__")
    out_path = os.path.join(output_dir, f"{safe_name}.jsonl")
    os.makedirs(output_dir, exist_ok=True)

    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for item in tqdm(ds, desc=f"  Saving", unit="svg"):
            svg = item[svg_col]
            if isinstance(svg, str) and svg.strip():
                f.write(json.dumps({"svg": svg}, ensure_ascii=False) + "\n")
                count += 1

    print(f"  Saved {count:,} SVGs → {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Download SVG datasets from HuggingFace")
    parser.add_argument("--output_dir", default="data/raw", help="Output directory for JSONL files")
    parser.add_argument("--primary_only", action="store_true",
                        help="Download only svg-icons-simple (fastest)")
    parser.add_argument("--with_emoji", action="store_true",
                        help="Also download svg-emoji-simple")
    args = parser.parse_args()

    to_download = [DATASETS["primary"]]
    if args.with_emoji and not args.primary_only:
        to_download.append(DATASETS["emoji"])

    paths = []
    for name in to_download:
        try:
            path = download_one(name, args.output_dir)
            paths.append(path)
        except Exception as e:
            print(f"ERROR downloading {name}: {e}")

    print(f"\nDone. Downloaded {len(paths)} dataset(s) to '{args.output_dir}/'")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
