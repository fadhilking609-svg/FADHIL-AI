# mygpt — a GPT built from scratch

A minimal, readable implementation of a GPT-style decoder-only transformer,
trained on your own text data. Roughly 300 lines total across `model.py`
(architecture), `train.py` (training loop), `prepare_data.py` (tokenization),
and `chat.py` (inference). No hidden magic — read the files, they're short.

## Setup

```bash
pip install torch numpy
```

(A GPU with CUDA, or Apple Silicon with MPS, will be far faster than CPU,
but CPU works for small experiments.)

## 1. Get training data

Any large plain-text file works to start. E.g. the classic tiny Shakespeare
corpus for a first smoke test:

```bash
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```

For anything resembling real chat quality you'll eventually want much more
data (hundreds of MB–GB) — e.g. a subset of a web-text corpus like
[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) — and to
switch `prepare_data.py` to the tiktoken (subword) tokenizer noted inside it.

## 2. Tokenize it

```bash
python prepare_data.py input.txt
```

Produces `train.bin`, `val.bin`, `meta.pkl`.

## 3. Train

```bash
python train.py
```

Edit the hyperparameters at the top of `train.py` (model size, batch size,
`max_iters`) to match your hardware and data size. Checkpoints save to
`checkpoints/ckpt.pt` whenever validation loss improves.

Rough guide:
- Tiny Shakespeare + default config: a few minutes to an hour on a GPU,
  produces Shakespeare-ish gibberish — good for verifying the pipeline works.
- A real chatbot: much more data, a bigger model (`n_layer`/`n_head`/`n_embd`),
  and far more compute/time. This is the honest gap between a toy and ChatGPT.

## 4. Chat with it

```bash
python chat.py
```

## Where this sits relative to "ChatGPT"

This script gives you **pretraining only** — a model that continues text.
To get something that behaves like an assistant (follows instructions,
refuses badly, has a "chat" feel) you need two more stages on top of this:

1. **Instruction fine-tuning**: continue training on (prompt, response) pairs
   instead of raw text, so the model learns to respond rather than just
   autocomplete. Same `train.py` loop, different data format.
2. **Preference alignment** (DPO is the simplest to implement yourself):
   train on pairs of (preferred, rejected) responses so the model's outputs
   get ranked and steered toward what people actually want.

Once this base pipeline is working end-to-end, ask me for the fine-tuning
and DPO scripts and I'll build on top of what's here.

## Scaling up

- Swap the char-level tokenizer for tiktoken (see the comment in
  `prepare_data.py`) — subword tokens make the vocab far more efficient.
- Increase `n_layer`, `n_head`, `n_embd` in `train.py` as you get more
  data/compute.
- For serious scale, look at [nanoGPT](https://github.com/karpathy/nanoGPT)
  and its bigger sibling, [nanochat](https://github.com/karpathy/nanochat),
  which add multi-GPU training, mixed precision, and more.
