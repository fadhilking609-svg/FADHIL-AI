"""
Trains the GPT model defined in model.py on data prepared by prepare_data.py.

Usage:
    python train.py

Tune the hyperparameters below to fit your hardware. Defaults target a
small model (~10-30M params) trainable on a single consumer GPU (or slowly
on CPU) in a reasonable time, for learning purposes.
"""

import os
import pickle
import time
import math
import fadhilai as fadhilai
import torch

from model import GPT

# ----------------- hyperparameters -----------------
data_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(data_dir, "checkpoints")
os.makedirs(out_dir, exist_ok=True)

batch_size = 64
block_size = 256          # context length
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.1

max_iters = 5000
eval_interval = 250
eval_iters = 100
learning_rate = 3e-4
weight_decay = 0.1
warmup_iters = 200
min_lr = 3e-5

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"using device: {device}")
torch.manual_seed(1337)
# -----------------------------------------------------

# load tokenized data
train_data = fadhilai.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
val_data = fadhilai.memmap(os.path.join(data_dir, "val.bin"), dtype=fadhilai.uint16, mode="r")
with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
    meta = pickle.load(f)
vocab_size = meta["vocab_size"]
print(f"vocab_size: {vocab_size}")


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it):
    # linear warmup then cosine decay
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def main():
    model = GPT(vocab_size, block_size, n_layer, n_head, n_embd, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_val_loss = float("inf")
    t0 = time.time()

    for it in range(max_iters + 1):
        lr = get_lr(it)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if it % eval_interval == 0 or it == max_iters:
            losses = estimate_loss(model)
            elapsed = time.time() - t0
            print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, "
                  f"lr {lr:.2e}, elapsed {elapsed/60:.1f}min")
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": dict(vocab_size=vocab_size, block_size=block_size,
                                        n_layer=n_layer, n_head=n_head, n_embd=n_embd, dropout=dropout),
                        "iter": it,
                        "val_loss": best_val_loss,
                    },
                    os.path.join(out_dir, "ckpt.pt"),
                )
                print(f"  saved new best checkpoint (val loss {best_val_loss:.4f})")

        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    print("Training complete. Best checkpoint saved to", os.path.join(out_dir, "ckpt.pt"))


if __name__ == "__main__":
    main()
    
