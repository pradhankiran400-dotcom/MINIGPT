import argparse
import torch
from src.config import config
from src.model import MiniGPT
from src.tokenizer import load_tokenizer


def load_trained_model() -> MiniGPT:
    ckpt_path = config.checkpoint_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run `python -m src.train` first.")

    model = MiniGPT(config).to(config.device)
    checkpoint = torch.load(ckpt_path, map_location=config.device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(
        f"Loaded best_model.pt (step {checkpoint['step']} | "
        f"Val Loss: {checkpoint['best_val_loss']:.4f} | PPL: {checkpoint['val_ppl']:.2f})\n"
    )
    return model


def generate_text(
    model: MiniGPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 40,
) -> str:
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    input_ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([input_ids], dtype=torch.long, device=config.device)

    out_ids = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )[0].tolist()

    # Stop cleanly at the first <|endoftext|> token after the prompt
    generated_part = out_ids[len(input_ids) :]
    if eos_id in generated_part:
        generated_part = generated_part[: generated_part.index(eos_id)]

    return tokenizer.decode(input_ids + generated_part)


def main():
    parser = argparse.ArgumentParser(description="Generate text using trained MiniGPT.")
    parser.add_argument("--prompt", type=str, default="Once upon a time, a little", help="Starting text prompt")
    parser.add_argument("--max_tokens", type=int, default=200, help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (lower = safer)")
    parser.add_argument("--top_k", type=int, default=40, help="Top-k filtering")
    args = parser.parse_args()

    tokenizer = load_tokenizer()
    model = load_trained_model()

    print(f"Prompt: {args.prompt}\n" + "-" * 50)
    story = generate_text(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(story)


if __name__ == "__main__":
    main()