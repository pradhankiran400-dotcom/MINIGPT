import math
import time
from contextlib import nullcontext
import matplotlib.pyplot as plt
import torch
from src.config import config
from src.dataset import get_batch
from src.model import MiniGPT


def get_lr(it: int) -> float:
    """Linear warmup followed by cosine annealing decay."""
    if it < config.warmup_iters:
        return config.learning_rate * (it + 1) / (config.warmup_iters + 1)
    if it > config.max_iters:
        return config.min_lr
    decay_ratio = (it - config.warmup_iters) / (config.max_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return config.min_lr + coeff * (config.learning_rate - config.min_lr)


@torch.no_grad()
def estimate_loss(model: MiniGPT, ctx) -> dict[str, float]:
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            x, y = get_batch(split)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_loss_plot(steps: list[int], train_losses: list[float], val_losses: list[float]):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="Train Loss", linewidth=2)
    plt.plot(steps, val_losses, label="Val Loss", linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("MiniGPT Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plot_path = config.output_dir / "loss_curve.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved loss curve to {plot_path}")


def train():
    torch.manual_seed(config.seed)
    if config.device == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    # AMP setup: prefer bfloat16 on Ampere+ GPUs (RTX 3050), else float16
    if config.device == "cuda" and config.use_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    else:
        amp_dtype = torch.float32
        ctx = nullcontext()
        scaler = torch.amp.GradScaler("cuda", enabled=False)

    model = MiniGPT(config).to(config.device)
    optimizer = model.configure_optimizers(config.weight_decay, config.learning_rate)

    print(f"Training MiniGPT ({model.count_parameters() / 1e6:.2f}M params) on {config.device} | dtype: {amp_dtype}")
    print(
        f"Effective batch size: {config.batch_size * config.grad_accum_steps} "
        f"({config.batch_size * config.grad_accum_steps * config.block_size:,} tokens/step)\n"
    )

    best_val_loss = float("inf")
    eval_steps, train_history, val_history = [], [], []
    t0 = time.time()

    for step in range(config.max_iters + 1):
        # Update learning rate
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # Periodic evaluation & checkpointing
        if step % config.eval_interval == 0 or step == config.max_iters:
            losses = estimate_loss(model, ctx)
            val_ppl = math.exp(min(losses["val"], 20.0))
            elapsed = time.time() - t0
            print(
                f"Step {step:4d}/{config.max_iters} | "
                f"Train Loss: {losses['train']:.4f} | "
                f"Val Loss: {losses['val']:.4f} | "
                f"Val PPL: {val_ppl:6.2f} | "
                f"LR: {lr:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

            eval_steps.append(step)
            train_history.append(losses["train"])
            val_history.append(losses["val"])

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                ckpt_path = config.checkpoint_dir / "best_model.pt"
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_loss": best_val_loss,
                        "val_ppl": val_ppl,
                    },
                    ckpt_path,
                )

        if step == config.max_iters:
            break

        # Gradient accumulation loop
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config.grad_accum_steps):
            x, y = get_batch("train")
            with ctx:
                _, loss = model(x, y)
                loss = loss / config.grad_accum_steps
            scaler.scale(loss).backward()

        # Clip gradients & step optimizer
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    save_loss_plot(eval_steps, train_history, val_history)
    print(f"\nTraining complete! Best Val Loss: {best_val_loss:.4f} (PPL: {math.exp(best_val_loss):.2f})")


if __name__ == "__main__":
    train()