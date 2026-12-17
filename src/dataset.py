from itertools import islice
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from src.config import config
from src.tokenizer import load_tokenizer


def prepare_data(train_stories: int = 50_000, val_stories: int = 2_000):
    config.data_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer()
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    splits = {
        "train": ("train", train_stories),
        "val": ("validation", val_stories),
    }

    for split_name, (hf_split, count) in splits.items():
        print(f"\nStreaming and tokenizing {split_name} split ({count:,} stories)...")
        stream = load_dataset("roneneldan/TinyStories", split=hf_split, streaming=True)

        all_ids = []
        for row in tqdm(islice(stream, count), total=count, desc=f"Encoding {split_name}"):
            ids = tokenizer.encode(row["text"]).ids
            ids.append(eos_id)
            all_ids.extend(ids)

        arr = np.array(all_ids, dtype=np.uint16)
        out_path = config.data_dir / f"{split_name}.bin"
        arr.tofile(out_path)
        print(f"Saved {len(arr):,} tokens to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def get_batch(split: str):
    bin_path = config.data_dir / f"{split}.bin"
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")

    ix = torch.randint(len(data) - config.block_size - 1, (config.batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + config.block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + config.block_size].astype(np.int64)) for i in ix])

    if config.device == "cuda":
        x = x.pin_memory().to(config.device, non_blocking=True)
        y = y.pin_memory().to(config.device, non_blocking=True)
    else:
        x, y = x.to(config.device), y.to(config.device)

    return x, y


if __name__ == "__main__":
    prepare_data()
    xb, yb = get_batch("train")
    print(f"\nBatch sanity check -> x: {tuple(xb.shape)}, y: {tuple(yb.shape)}, device: {xb.device}")