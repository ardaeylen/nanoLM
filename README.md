# lmforge

A small GPT-style language model written from scratch in PyTorch, from the tokenizer to the inference loop. The goal is to understand LLM inference by building it piece by piece: a byte-level BPE tokenizer, a decoder-only transformer, a KV cache, RoPE with context shifting, and sliding-window attention with a rolling-buffer cache.

Every model here is trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) on a MacBook Air (M4), and every inference optimization is checked against a reference forward pass before it counts.

> **Status:** work in progress. Next up: an offline inference engine (requests, a batched sampler and a `step()` loop), then an evaluation script. See [Roadmap](#roadmap).

## Highlights

- **Tokenizer from scratch:** byte-level BPE with the GPT-2 split pattern and special-token handling, 8,192-token vocabulary. Its merges match an independent reference BPE, and all tokenizer tests pass.
- **Three model variants, one config system:** absolute positions, RoPE, and RoPE with sliding-window attention (SWA), all ~21M parameters and selected from one `ModelConfig`.
- **KV cache:** prefill and decode paths, with cached logits matching a full forward pass (max difference 1.2e-5).
- **Context shift instead of re-prefill:** when the context is full, drop the oldest tokens and rotate the cached keys back with RoPE. **5.4× faster decoding** than re-prefilling the window on every step.
- **Sliding-window attention with a rolling buffer:** a band mask in training and a fixed W-slot ring buffer at inference. Generation matches a full band-mask forward pass (~1e-6) for W = 32, 96, 100 and 128.

## Model variants

All variants use 4 blocks, hidden size 512, 16 heads and a 128-token context.

| `--model-type` | `--positional-encoding` | Attention | Parameters | Inference cache |
|---|---|---|---|---|
| `causaltransformer` | `absolute` | full causal | 21.07M | KV cache, re-prefill when full |
| `causaltransformer` | `rope` | full causal | 21.00M | KV cache + context shift |
| `swatransformer` | `rope` | sliding window, W = 32 by default | 21.00M | rolling buffer of W slots |

## Results

### Training

Same settings for every run: 5,000 iterations, batch 64, AdamW at lr 1e-3, context 128, on Apple M4 Air (MPS). Each run takes about 1 h 50 min. The validation split is the last 1% of the token stream.

| Model | Train loss | Validation loss | Notes |
|---|---|---|---|
| Causal + absolute positions | 2.106 | 2.086 | lowest periodic evaluation during training |
| Causal + RoPE | 2.078 | 2.048 | mean of 200 random batches per split |
| SWA (W = 32) + RoPE | 2.079 | 2.048 | mean of 200 random batches per split |

The rows don't come from the exact same batches, so they aren't a fair comparison yet. All three models will be re-measured on the same batches with the evaluation script (see [Roadmap](#roadmap)).

### Inference

Decoding past the 128-token context, on CPU (4 blocks, 512 hidden, 16 heads, 8K vocabulary):

| Method | tokens/s | Speedup |
|---|---|---|
| Re-prefill the window on every step | 105 | 1.0× |
| Context shift, drop 1 token | 473 | 4.5× |
| Context shift, drop 32 tokens | 569 | 5.4× |
| Context shift, drop 64 tokens | 555 | 5.3× |

Correctness checks:

- **KV cache:** logits match a full forward pass (max difference 1.2e-5); 300 greedy tokens are identical.
- **Context shift:** renumbering positions and keeping absolute positions give the same logits (max difference 6e-7), over drop sizes 1/32/64 and 10- and 200-token prompts.
- **Rolling buffer:** 20 cases (W = 32/96/100/128 × prompts of 1–128 tokens, 250 generated tokens each) match a full band-mask forward pass to ~1e-6. With W = 128, SWA output is identical to the causal RoPE model.

These checks currently run as standalone scripts; moving them into `tests/` is on the roadmap.

## How the inference path works

**KV cache.** Prefill runs the prompt once and stores each layer's keys and values. Each decode step then runs only the new token and attends to the cache.

**Context shift (causal + RoPE).** RoPE rotations add up: a key cached at position 103 and rotated by −100 equals the same key computed at position 3. So when the cache reaches 128 tokens, the model drops the oldest `n` keys and values, rotates the remaining keys by −n, and continues from position 128 − n. No forward pass is needed.

```
cache full:   A  B  C  D  E  F  G  H        positions 0..7
drop 3:                D  E  F  G  H        positions 3..7
rotate by −3:          D  E  F  G  H        positions 0..4
next token:            D  E  F  G  H  I     I gets position 5
```

**Rolling buffer (SWA + RoPE).** The model is trained so that every token sees only the last W tokens, so the cache never needs more than W entries. Token `n` is written to slot `n mod W`, overwriting the token that just left the window. Three counters keep it correct:

| Counter | Changes | Used for |
|---|---|---|
| `token_pos` | +1 per token, −32 when the angle table is about to run out | RoPE angles (stay below 128) |
| `n_written` | +1 per token, never decreases | how many slots are filled |
| `buffer_pos` | `n_written mod W` | which slot to write next |

In SWA the ring already decides which token leaves, so the context shift only renumbers positions and never drops a token.

## Quick start

Requires Python 3.11+. Install the package in editable mode from the repository root (`dev` adds pytest):

```bash
pip install -e ".[dev]"
```

Scripts live in `scripts/` and can be run from any folder. Relative paths are resolved against fixed folders, not the current directory: tokenizer files and data against `data/tokenizer/`, run folders against `checkpoints/`.

**1. Get the data.** Download TinyStories and write it as one text file, with `<|endoftext|>` between stories (run this one from the repository root, since the output path is relative):

```python
from lmforge.tokenizer.dataset import load_hf_dataset, seperate_dataset_sentences_with_special_token
ds = load_hf_dataset("roneneldan/TinyStories")
seperate_dataset_sentences_with_special_token(ds, "data/tokenizer/tinystories_sample.txt")
```

**2. Train the tokenizer.** Trains the 8,192-token BPE on the first 10M characters:

```bash
python scripts/tokenizer_trainer.py --tokenizer-train-data tinystories_sample.txt --output-tok-cfg-name tokenizer_8k.json
```

**3. Pre-tokenize.** Encodes the whole corpus once into `data/tokenizer/tinystories_8k.bin`, a `uint16` array that training reads with `np.memmap` (about 467M tokens, 0.93 GB):

```bash
python scripts/pre_tokenizer.py --tokenizer-config-path tokenizer_8k.json --data-path tinystories_sample.txt --output-data-name tinystories_8k
```

**4. Train.** Each run gets its own folder, `checkpoints/<model-type>/<date_time>/`, holding `model.pth`, `model_config.json`, `train_config.json` and a copy of the tokenizer.

```bash
python scripts/model_trainer.py --model-type causaltransformer --positional-encoding rope --device mps
```

```bash
python scripts/model_trainer.py --model-type swatransformer --positional-encoding rope --window-size 32 --device mps
```

Run `python scripts/model_trainer.py --help` for every option (blocks, hidden size, heads, learning rate, evaluation frequency, device, tokenizer and data names).

**5. Generate.** Loads the model and tokenizer from a run folder (relative to `checkpoints/`) and generates from `<|endoftext|>`:

```bash
python scripts/inference.py --model-run-dir causaltransformer/<run> --max-generation-tokens 500 --device cpu
```

**6. Profile.** Measures TTFT, TPOT and throughput for a run folder; results go to `<run>/profile/`:

```bash
python scripts/profile_models.py --model-run-dir causaltransformer/<run> --device mps
```

**Tests:**

```bash
pytest
```

The tokenizer tests need `data/tokenizer/tiny_shakespeare.txt` and are skipped without it.

## Repository layout

```
pyproject.toml           package metadata; `pip install -e .` makes `lmforge` importable everywhere
src/lmforge/
  paths.py               the one place that knows where checkpoints/ and data/ live
  tokenizer/             byte-level BPE (base + GPT-2/GPT-4 regex split), TinyStories download, pre-tokenization
  models/                ModelConfig; attention variants, RoPE, KV cache, context shift, SWA + rolling buffer
  training/              training loop, run folders, checkpoint saving
  profiling/             device timers, torch.profiler sessions, latency results (TTFT, TPOT)
  engine/                inference engine: requests, sampling params, batched sampler
  utils/                 checkpoint and config loading, hardware info
scripts/                 thin command-line entry points: tokenizer_trainer, pre_tokenizer, model_trainer, inference, profile_models
tests/                   pytest: every module imports, tokenizer (incl. an independent reference BPE), sampler
checkpoints/  data/      run folders and datasets (gitignored)
```

## Roadmap

- [x] BPE tokenizer with special tokens, matched against a reference implementation
- [x] Decoder-only transformer with absolute positions, trained on TinyStories
- [x] KV cache (prefill / decode)
- [x] RoPE and context shift
- [x] Sliding-window attention with a rolling-buffer cache
- [x] Config-driven training and per-run folders
- [ ] Profiling harness: TTFT, TPOT, tokens/s, KV-cache memory, `torch.profiler`
- [ ] Evaluation script: perplexity, loss by position, re-measure all three variants on the same batches
- [ ] Move the inference correctness checks into `tests/`
- [ ] Chunked prefill for prompts longer than the window
- [ ] Attention sinks (StreamingLLM)
- [ ] Batched decoding, then continuous batching and paged attention
- [ ] Supervised fine-tuning with chat tokens
- [ ] Scale to GPT-2 124M on a rented GPU

## References

- Karpathy, [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) and [build-nanogpt](https://github.com/karpathy/build-nanogpt)
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
- Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) (2021)
- Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825) (2023): sliding window and rolling buffer cache
- Xiao et al., [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (2023)
- Eldan and Li, [TinyStories](https://arxiv.org/abs/2305.07759) (2023)
