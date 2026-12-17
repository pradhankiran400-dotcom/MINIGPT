from dataclasses import dataclass
from pathlib import Path
import torch


@dataclass
class GPTConfig:
    # Paths
    root_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = root_dir / "data"
    checkpoint_dir: Path = root_dir / "checkpoints"
    output_dir: Path = root_dir / "outputs"
    tokenizer_path: Path = data_dir / "bpe_tokenizer.json"

    # Tokenizer & Model Architecture (~16M params)
    vocab_size: int = 8192
    block_size: int = 256      # Context length
    n_layer: int = 6           # Transformer blocks
    n_head: int = 6            # Attention heads (head_dim = 64)
    n_embd: int = 384          # Embedding dimension
    dropout: float = 0.1
    bias: bool = False         # Modern GPT/Llama style (no bias in Linear/LayerNorm)

    # Training (Tuned for 6 GB VRAM)
    batch_size: int = 32       # Micro-batch size
    grad_accum_steps: int = 4  # Effective batch size = 32 * 4 = 128 sequences
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 50
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0

    # System
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True


config = GPTConfig()