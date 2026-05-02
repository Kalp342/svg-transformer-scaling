import argparse
import json
import math
import os

import numpy as np
import torch
from lxml import etree
from tokenizers import Tokenizer
from tqdm import tqdm

from model.transformer import Transformer, TransformerConfig
from model.mup_transformer import MuTransformer, MuTransformerConfig


def get_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(checkpoint_path: str, device: str):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"]
    is_mup = ckpt.get("mup", False)

    if is_mup:
        config = MuTransformerConfig.from_dict(cfg_dict)
        model = MuTransformer(config)
    else:
        config = TransformerConfig.from_dict(cfg_dict)
        model = Transformer(config)

    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, config


def compute_perplexity(model, test_data: np.ndarray, seq_len: int, micro_batch: int,
                        device: str, n_batches: int = 200) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():
        for _ in tqdm(range(n_batches), desc="  Computing perplexity"):
            if len(test_data) <= seq_len:
                break
            ix = torch.randint(len(test_data) - seq_len, (micro_batch,))
            x = torch.stack([torch.from_numpy(test_data[i:i+seq_len].astype(np.int64)) for i in ix]).to(device)
            y = torch.stack([torch.from_numpy(test_data[i+1:i+seq_len+1].astype(np.int64)) for i in ix]).to(device)
            _, loss = model(x, y)
            total_loss += loss.item()
            total_batches += 1

    avg_loss = total_loss / max(1, total_batches)
    return math.exp(avg_loss)


def is_valid_xml(svg: str) -> bool:
    try:
        etree.fromstring(svg.encode("utf-8"))
        return True
    except Exception:
        return False


def has_svg_root(svg: str) -> bool:
    try:
        root = etree.fromstring(svg.encode("utf-8"))
        return root.tag in ("svg", "{http://www.w3.org/2000/svg}svg")
    except Exception:
        return False


def can_render(svg: str) -> bool:
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=svg.encode("utf-8"), write_to=None)
        return True
    except Exception:
        return False


def tags_are_balanced(svg: str) -> bool:
    return is_valid_xml(svg)


def generate_samples(model, tokenizer, special: dict, n_samples: int,
                      max_new_tokens: int, temperature: float, top_k: int,
                      device: str) -> list[str]:
    bos_id = special["bos_id"]
    eos_id = special["eos_id"]
    prefix = "<svg"
    samples = []

    for _ in tqdm(range(n_samples), desc="  Generating samples"):
        enc = tokenizer.encode(prefix)
        ids = enc.ids[:-1] if enc.ids and enc.ids[-1] != bos_id else enc.ids
        idx = torch.tensor([ids], dtype=torch.long, device=device)

        with torch.no_grad():
            out = model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k if top_k > 0 else None,
                eos_token_id=eos_id,
            )

        token_ids = out[0].tolist()
        filtered = [t for t in token_ids if t not in (bos_id, eos_id)]
        svg_text = tokenizer.decode(filtered)
        samples.append(svg_text)

    return samples


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained SVG model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default="data/tokenized")
    parser.add_argument("--out_dir", default="eval_results")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--micro_batch", type=int, default=8)
    parser.add_argument("--perplexity_batches", type=int, default=200,
                        help="Number of random batches for perplexity estimation")
    parser.add_argument("--n_gen_samples", type=int, default=100,
                        help="Number of samples to generate for validity metrics")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--skip_render", action="store_true",
                        help="Skip CairoSVG render check (faster)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device(args.device)
    print(f"Device: {device}")

    print(f"Loading model from {args.checkpoint} ...")
    model, config = load_model(args.checkpoint, device)

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    sp_path = os.path.join(args.data_dir, "special_tokens.json")
    tokenizer = Tokenizer.from_file(tok_path)
    with open(sp_path) as f:
        special = json.load(f)

    test_path = os.path.join(args.data_dir, "test.bin")
    test_data = np.memmap(test_path, dtype=np.uint16, mode="r")

    print("\nComputing perplexity on test set ...")
    ppl = compute_perplexity(model, test_data, args.seq_len, args.micro_batch,
                              device, args.perplexity_batches)
    print(f"  Perplexity: {ppl:.2f}")

    print(f"\nGenerating {args.n_gen_samples} samples for validity checks ...")
    samples = generate_samples(model, tokenizer, special, args.n_gen_samples,
                                args.max_new_tokens, args.temperature, args.top_k, device)

    n_valid_xml = sum(is_valid_xml(s) for s in samples)
    n_svg_root = sum(has_svg_root(s) for s in samples)
    n_balanced = sum(tags_are_balanced(s) for s in samples)

    if args.skip_render:
        n_rendered = 0
        render_note = "(skipped)"
    else:
        print("  Checking render rate (CairoSVG) ...")
        n_rendered = sum(can_render(s) for s in tqdm(samples, desc="  Rendering"))
        render_note = f"{n_rendered}/{len(samples)} = {100*n_rendered/len(samples):.1f}%"

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Perplexity (test set)       : {ppl:.2f}")
    print(f"XML validity rate           : {n_valid_xml}/{len(samples)} = {100*n_valid_xml/len(samples):.1f}%")
    print(f"SVG root element rate       : {n_svg_root}/{len(samples)} = {100*n_svg_root/len(samples):.1f}%")
    print(f"Balanced tags rate          : {n_balanced}/{len(samples)} = {100*n_balanced/len(samples):.1f}%")
    if not args.skip_render:
        print(f"Render success rate         : {render_note}")

    results = {
        "checkpoint": args.checkpoint,
        "perplexity": ppl,
        "n_samples_evaluated": len(samples),
        "xml_validity_rate": n_valid_xml / len(samples),
        "svg_root_rate": n_svg_root / len(samples),
        "balanced_tags_rate": n_balanced / len(samples),
        "render_rate": n_rendered / len(samples) if not args.skip_render else None,
        "samples": [{"svg": s[:500], "valid_xml": is_valid_xml(s), "has_svg_root": has_svg_root(s)} for s in samples[:20]],
    }
    out_path = os.path.join(args.out_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()
