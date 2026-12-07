"""
Loads a trained checkpoint and lets you chat with / sample from the model
in a terminal loop.

Usage:
    python chat.py
"""

import os
import pickle
import torch

from model import GPT

data_dir = os.path.dirname(os.path.abspath(__file__))
ckpt_path = os.path.join(data_dir, "checkpoints", "ckpt.pt")

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
    meta = pickle.load(f)
stoi, itos = meta["stoi"], meta["itos"]

def encode(s):
    return [stoi[c] for c in s if c in stoi]

def decode(ids):
    return "".join(itos[i] for i in ids)

checkpoint = torch.load(ckpt_path, map_location=device)
config = checkpoint["config"]
model = GPT(**config).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
print(f"Loaded checkpoint from iter {checkpoint['iter']} (val loss {checkpoint['val_loss']:.4f})")

print("\nType a prompt and press Enter. Ctrl+C to quit.\n")
while True:
    try:
        prompt = input("You: ")
    except (KeyboardInterrupt, EOFError):
        print("\nbye!")
        break
    if not prompt.strip():
        continue

    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=200, temperature=0.8, top_k=40)
    generated = decode(out[0].tolist())
    print("Model:", generated[len(prompt):])
    print()
