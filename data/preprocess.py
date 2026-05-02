import argparse
import json
import os
import re
import random
from typing import Optional

from lxml import etree
from tqdm import tqdm


_RE_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_RE_PI = re.compile(r"<\?.*?\?>", re.DOTALL)
_RE_DOCTYPE = re.compile(r"<!DOCTYPE[^>]*>", re.IGNORECASE)
_RE_MULTI_WS = re.compile(r"[ \t]+")
_RE_NEWLINES = re.compile(r"\n{2,}")
_RE_FLOAT = re.compile(r"\b(\d+\.\d{2,})\b")


def _round_floats(text: str) -> str:
    def _round(m):
        return f"{float(m.group(1)):.1f}"
    return _RE_FLOAT.sub(_round, text)


def clean_svg(svg: str) -> Optional[str]:
    svg = _RE_COMMENT.sub("", svg)
    svg = _RE_PI.sub("", svg)
    svg = _RE_DOCTYPE.sub("", svg)

    svg = _round_floats(svg)

    lines = [_RE_MULTI_WS.sub(" ", line).strip() for line in svg.splitlines()]
    svg = "\n".join(line for line in lines if line)
    svg = _RE_NEWLINES.sub("\n", svg).strip()

    return svg if svg else None


def is_valid_xml(svg: str) -> bool:
    try:
        etree.fromstring(svg.encode("utf-8"))
        return True
    except etree.XMLSyntaxError:
        return False


def can_render(svg: str) -> bool:
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=None)
        return True
    except Exception:
        return False


def process_file(input_path: str, min_chars: int, max_chars: int,
                 check_render: bool) -> list[dict]:
    records = []
    with open(input_path, encoding="utf-8") as f:
        lines = f.readlines()

    for line in tqdm(lines, desc=f"  Processing {os.path.basename(input_path)}", unit="svg"):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        raw = obj.get("svg", "")
        if not isinstance(raw, str):
            continue

        cleaned = clean_svg(raw)
        if cleaned is None:
            continue

        if len(cleaned) < min_chars or len(cleaned) > max_chars:
            continue

        if not is_valid_xml(cleaned):
            continue

        if check_render and not can_render(cleaned):
            continue

        records.append({"svg": cleaned})

    return records


def main():
    parser = argparse.ArgumentParser(description="Preprocess SVG JSONL files")
    parser.add_argument("--input_dir", default="data/raw",
                        help="Directory with raw JSONL files from download.py")
    parser.add_argument("--output_dir", default="data/processed",
                        help="Output directory for cleaned JSONL")
    parser.add_argument("--min_chars", type=int, default=50,
                        help="Minimum SVG character length (default: 50)")
    parser.add_argument("--max_chars", type=int, default=8192,
                        help="Maximum SVG character length (default: 8192)")
    parser.add_argument("--check_render", action="store_true",
                        help="Also validate rendering with CairoSVG (slow)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)

    input_files = [
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir)
        if f.endswith(".jsonl")
    ]
    if not input_files:
        raise FileNotFoundError(f"No JSONL files found in {args.input_dir}")

    all_records = []
    for path in input_files:
        n_before = _count_lines(path)
        records = process_file(path, args.min_chars, args.max_chars, args.check_render)
        print(f"  {os.path.basename(path)}: {n_before:,} → {len(records):,} SVGs")
        all_records.extend(records)

    random.shuffle(all_records)

    out_path = os.path.join(args.output_dir, "all_svgs.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_after_cleaning": len(all_records),
        "min_chars": args.min_chars,
        "max_chars": args.max_chars,
        "output_file": out_path,
    }
    stats_path = os.path.join(args.output_dir, "preprocess_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\nTotal SVGs after cleaning: {len(all_records):,}")
    print(f"Output: {out_path}")
    print(f"Stats : {stats_path}")


def _count_lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


if __name__ == "__main__":
    main()
