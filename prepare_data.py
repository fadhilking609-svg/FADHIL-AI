"""
Prepares a text dataset for training.

Usage:
    python prepare_data.py path/to/your_text_corpus.txt

Produces train.bin / val.bin (uint16 token id arrays) and meta.pkl
(vocab info) in the same directory as this script, ready for train.py.

Uses a simple character-level tokenizer by default (zero dependencies,
good for learning/small experiments). Swap in tiktoken (see comment
below) once you want a real subword vocabulary and better quality.
"""

import os
import sys
import pickle
import numpy as np

def main():
    if len(sys.argv) < 2:
        print("Usage: python prepare_data.py <path_to_text_file>")
        sys.exit(1)

    input_path = sys.argv[1]
    with open(input_path, "r", encoding="utf-8") as f:
        data = f.read()
    print(f"length of dataset in characters: {len(data):,}")

    # --- Character-level tokenizer ---
    chars = sorted(list(set(data)))
    vocab_size = len(chars)
    print(f"vocab size: {vocab_size}")
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    def encode(s):
        return [stoi[c] for c in s]

    # --- To use subword tokenization instead (recommended once you scale up),
    # comment out the block above and use tiktoken:
    #
    # import tiktoken
    # enc = tiktoken.get_encoding("gpt2")
    # encode = enc.encode
    # vocab_size = enc.n_vocab
    # itos = stoi = None  # not needed with tiktoken

    n = len(data)
    train_data = data[: int(n * 0.9)]
    val_data = data[int(n * 0.9):]

    train_ids = encode(train_data)
    val_ids = encode(val_data)
    print(f"train has {len(train_ids):,} tokens")
    print(f"val has {len(val_ids):,} tokens")

    out_dir = os.path.dirname(os.path.abspath(__file__))
    np.array(train_ids, dtype=np.uint16).tofile(os.path.join(out_dir, "train.bin"))
    np.array(val_ids, dtype=np.uint16).tofile(os.path.join(out_dir, "val.bin"))

    meta = {"vocab_size": vocab_size, "stoi": stoi, "itos": itos}
    with open(os.path.join(out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    print(f"Wrote train.bin, val.bin, meta.pkl to {out_dir}")


if __name__ == "__main__":
    main()
