from itertools import islice
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from src.config import config


def train_tokenizer(num_stories: int = 50_000):
    config.data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {num_stories:,} TinyStories samples for tokenizer training...")
    stream = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=config.vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
    )

    def text_iterator():
        for row in islice(stream, num_stories):
            yield row["text"]

    print(f"Training BPE tokenizer (vocab_size={config.vocab_size})...")
    tokenizer.train_from_iterator(text_iterator(), trainer=trainer, length=num_stories)

    tokenizer.save(str(config.tokenizer_path))
    print(f"Saved tokenizer to {config.tokenizer_path}")

    sample = "Once upon a time, a little robot learned to build transformers."
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded.ids)
    print(f"\nSanity Check:")
    print(f"  Original : {sample}")
    print(f"  Token IDs: {encoded.ids[:12]} ... (total {len(encoded.ids)} tokens)")
    print(f"  Decoded  : {decoded}")


def load_tokenizer() -> Tokenizer:
    if not config.tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {config.tokenizer_path}. Run `python -m src.tokenizer` first."
        )
    return Tokenizer.from_file(str(config.tokenizer_path))


if __name__ == "__main__":
    train_tokenizer()