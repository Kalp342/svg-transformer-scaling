import argparse
import json
import os

import torch
from tokenizers import Tokenizer

from model.transformer import Transformer, TransformerConfig
from model.mup_transformer import MuTransformer, MuTransformerConfig


BASE_PREFIX = "<svg"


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
    return model, config, ckpt


def load_tokenizer(data_dir: str):
    tok_path = os.path.join(data_dir, "tokenizer.json")
    tokenizer = Tokenizer.from_file(tok_path)

    sp_path = os.path.join(data_dir, "special_tokens.json")
    with open(sp_path) as f:
        special = json.load(f)

    return tokenizer, special


def encode_prefix(prefix: str, tokenizer: Tokenizer, bos_id: int, device: str) -> torch.Tensor:
    enc = tokenizer.encode(prefix)
    ids = enc.ids[:-1] if enc.ids and enc.ids[-1] != bos_id else enc.ids
    return torch.tensor([ids], dtype=torch.long, device=device)


def decode_tokens(ids: list[int], tokenizer: Tokenizer, bos_id: int, eos_id: int) -> str:
    filtered = [t for t in ids if t not in (bos_id, eos_id)]
    return tokenizer.decode(filtered)


def generate_sample(
    model,
    prefix_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eos_token_id: int,
) -> torch.Tensor:
    with torch.no_grad():
        output = model.generate(
            prefix_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k if top_k > 0 else None,
            top_p=top_p if top_p < 1.0 else None,
            eos_token_id=eos_token_id,
        )
    return output


def save_svg(svg_text: str, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg_text)


def try_render_png(svg_text: str, png_path: str) -> bool:
    try:
        import cairosvg
        cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), write_to=png_path)
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate SVG samples from trained model")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--data_dir", default="data/tokenized")
    parser.add_argument("--out_dir", default="generated", help="Output directory for SVG/PNG files")
    parser.add_argument("--n_samples", type=int, default=10, help="Number of samples to generate")
    parser.add_argument("--prefix", type=str, default=BASE_PREFIX,
                        help="SVG prefix string to condition on (default: '<svg')")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling (0 = disabled)")
    parser.add_argument("--top_p", type=float, default=0.95, help="Nucleus sampling threshold")
    parser.add_argument("--temperatures", nargs="+", type=float, default=None,
                        help="Run multiple temperatures (e.g. --temperatures 0.5 0.8 1.0)")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device(args.device)
    print(f"Device: {device}")

    print(f"Loading model from {args.checkpoint} ...")
    model, config, ckpt = load_model(args.checkpoint, device)
    n_params = ckpt.get("n_params", sum(p.numel() for p in model.parameters()))
    val_loss = ckpt.get("val_loss", float("nan"))
    print(f"  Model: {config.name}  |  params: {n_params:,}  |  val_loss: {val_loss:.4f}")

    tokenizer, special = load_tokenizer(args.data_dir)
    bos_id = special["bos_id"]
    eos_id = special["eos_id"]

    temperatures = args.temperatures if args.temperatures else [args.temperature]

    results = []
    for temp in temperatures:
        temp_dir = os.path.join(args.out_dir, f"temp_{temp}")
        os.makedirs(temp_dir, exist_ok=True)
        print(f"\nGenerating {args.n_samples} samples at temperature={temp}  prefix={repr(args.prefix[:40])}")

        for i in range(args.n_samples):
            prefix_ids = encode_prefix(args.prefix, tokenizer, bos_id, device)
            out_ids = generate_sample(model, prefix_ids, args.max_new_tokens,
                                      temp, args.top_k, args.top_p, eos_id)
            svg_text = decode_tokens(out_ids[0].tolist(), tokenizer, bos_id, eos_id)

            if not svg_text.strip().startswith("<"):
                svg_text = "<svg" + svg_text if "<svg" not in svg_text else svg_text

            svg_path = os.path.join(temp_dir, f"sample_{i:03d}.svg")
            png_path = os.path.join(temp_dir, f"sample_{i:03d}.png")
            save_svg(svg_text, svg_path)
            rendered = try_render_png(svg_text, png_path)

            status = "OK" if rendered else "render_failed"
            print(f"  [{i:3d}] {status}  len={len(svg_text)}  → {svg_path}")
            results.append({
                "index": i,
                "temperature": temp,
                "prefix": args.prefix,
                "svg_path": svg_path,
                "rendered": rendered,
                "length": len(svg_text),
                "svg_snippet": svg_text[:200],
            })

    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(results, f, indent=2)

    n_rendered = sum(r["rendered"] for r in results)
    print(f"\nGenerated {len(results)} samples, {n_rendered} rendered successfully.")
    print(f"Output directory: {args.out_dir}/")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
