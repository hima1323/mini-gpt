# mini-gpt

[![CI](https://github.com/hima1323/mini-gpt/actions/workflows/ci.yml/badge.svg)](https://github.com/hima1323/mini-gpt/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Licence](https://img.shields.io/badge/licence-MIT-informational)

A GPT-style, decoder-only transformer written from scratch in PyTorch and trained character by character on Tiny Shakespeare. Every part of the model, from the attention maths to the sampling loop and the key/value cache, is in about 250 lines of readable code, with tests that check the properties a language model must have.

**[Live demo](https://mini-gpt-shakespeare.streamlit.app/)** · [Results](#results) · [Train it on your GPU](#train-on-your-gpu) · [How it works](#how-it-works)

```text
ROMEO:
As You far the commons of cruel to fat,
And comfort the bare of a high, the crave
And hath grieved turn to the fieldier fame.
Here is the clouds think?

KING HENRY VI:
Sweet is too, though it shalt do me be done him.
```

<sub>Unedited sample from the bundled 0.8M-parameter model, trained for 9 minutes on a laptop CPU (temperature 0.8, top-k 40, seed 42).</sub>

## What is inside

- **Model** (`minigpt/model.py`): token and learned position embeddings, pre-norm blocks of causal multi-head self-attention and a GELU MLP, residual connections, final LayerNorm, and an output head tied to the token embedding. GPT-2 initialisation, including the `1/√(2·n_layer)` scaling of residual projections.
- **Fast attention**: PyTorch's fused `scaled_dot_product_attention` (FlashAttention on supported GPUs), plus an explicit path that returns the attention matrices for visualisation. A test checks that both give the same logits.
- **Key/value cache** for sampling, with a sliding window once the context is full. A test checks that cached and uncached greedy decoding produce the same tokens.
- **Sampling**: temperature, top-k and top-p (nucleus), seeded for reproducible output.
- **Training** (`minigpt/train.py`): AdamW with weight decay on matrices only, linear warm-up then cosine decay, gradient clipping, gradient accumulation, bfloat16/float16 autocast on CUDA, optional `torch.compile`, atomic checkpoints and resume.
- **Runs anywhere**: picks CUDA, then Apple MPS, then CPU.
- **Two tokenisers**: character level (65 symbols) and GPT-2 BPE through `tiktoken`.
- **Demo** (`app/streamlit_app.py`): write new Shakespeare, explore every attention head, and see the training curve.
- **Quality**: 24 unit tests, 6 Streamlit app tests, `ruff`, and GitHub Actions CI that also runs a short training job.

## Quick start

```bash
git clone https://github.com/hima1323/mini-gpt && cd mini-gpt
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,demo]"

python -m minigpt.prepare                              # downloads Tiny Shakespeare, writes data/shakespeare_char
python -m minigpt.sample --ckpt checkpoints/shakespeare-char-cpu.pt --prompt "JULIET:" --tokens 400
streamlit run app/streamlit_app.py                     # the demo, using the bundled checkpoint
```

## Train on your GPU

The full configuration is a 10.7M-parameter model (6 layers, 6 heads, width 384, 256 characters of context), the same shape as the well-known nanoGPT Shakespeare baseline.

```bash
# NVIDIA GPU (CUDA). Install the CUDA build of PyTorch first: https://pytorch.org/get-started/locally/
python -m minigpt.prepare
python -m minigpt.train --config configs/shakespeare_char.toml

# Linux with a recent GPU: compile the model for extra speed
python -m minigpt.train --config configs/shakespeare_char.toml --set train.compile=true

# Apple silicon (MPS) is picked automatically; a smaller batch helps on 8 GB machines
python -m minigpt.train --config configs/shakespeare_char.toml --set train.batch_size=32

# Short of GPU memory? Halve the batch and accumulate two steps (same effective batch)
python -m minigpt.train --config configs/shakespeare_char.toml --set train.batch_size=32 train.grad_accum_steps=2

# Resume after a stop
python -m minigpt.train --config configs/shakespeare_char.toml --resume runs/shakespeare-char/ckpt.pt
```

Then sample, plot and use your model in the demo:

```bash
python -m minigpt.sample --ckpt runs/shakespeare-char/ckpt.pt --prompt "ROMEO:" --tokens 600 --temperature 0.8
python -m minigpt.viz runs/shakespeare-char/log.jsonl --out assets/loss_gpu.png --title "10.7M parameters, GPU"
MINIGPT_CKPT=runs/shakespeare-char/ckpt.pt streamlit run app/streamlit_app.py
```

Any setting can be changed from the command line with `--set section.key=value`, for example `--set model.n_layer=8 train.max_iters=8000`. Every run writes `config.json`, `log.jsonl` (one JSON line per log step) and `ckpt.pt` (best validation loss) to its `out_dir`.

To share your GPU model in the demo, export a small weights-only copy that carries its own vocabulary:

```bash
python scripts/export_checkpoint.py runs/shakespeare-char/ckpt.pt checkpoints/shakespeare-char.pt \
    --log runs/shakespeare-char/log.jsonl
```

## Results

| Model | Parameters | Hardware | Iterations | Time | Train loss | Validation loss |
|---|---:|---|---:|---:|---:|---:|
| `shakespeare_char_cpu.toml` (4 layers, width 128, context 128) | 0.80M | 4-core CPU | 5,000 | about 9 min | 1.254 | **1.523** |
| `shakespeare_char.toml` (6 layers, width 384, context 256) | 10.7M | your GPU | 5,000 | | | |

Losses are mean cross-entropy in nats per character over 50 random batches; validation is the last 10% of the corpus, which the model never trains on. A uniform guess over 65 characters scores ln 65 ≈ 4.17. For reference, nanoGPT reports a validation loss of about 1.47 for the same 10.7M shape; the second row is for your own run.

![Training curve](assets/loss_cpu.png)

The gap between the curves opens slowly and validation loss is still falling at the end, so the small model is limited by its size, not by overfitting.

### A head that finds the start of the line

![Attention of layer 2, head 4](assets/attention.png)

Layer 2, head 4 of the bundled model has learnt to track line breaks. Over 30 random 128-character windows of held-out text, it puts **90%** of its attention on newline characters and **81%** on the most recent one; no other head goes above 14%. Knowing how far it is from the start of the line probably helps the model place names, colons and verse breaks. You can explore every head in the demo's Attention view, or rerun the measurement with `python scripts/probe_heads.py`.

### Sampling speed

`python scripts/bench_kv_cache.py --tokens 1000` times sampling with and without the key/value cache. On the 4-core CPU the bundled model writes about 585 characters a second with the cache and 565 without. The gain is small here because the model is tiny and its context is only 128 characters, so the work saved per step is little; it grows with the width and context of the model, so expect a larger gap on the 10.7M model.

## Demo

Try it at [mini-gpt-shakespeare.streamlit.app](https://mini-gpt-shakespeare.streamlit.app/), or run it locally: `streamlit run app/streamlit_app.py` opens three views:

1. **Write**: pick an opening, set length, temperature, top-k, top-p and seed, and download the result.
2. **Attention**: an interactive heatmap for any layer and head, or the average over heads, with the characters the last position looks at most.
3. **The model**: the training curve and the architecture at a glance.

It runs on CPU and loads the bundled 3.3 MB checkpoint, so it deploys on Streamlit Community Cloud as is (`requirements.txt` pulls the CPU build of PyTorch).

To deploy your own copy: on share.streamlit.io choose **Create app**, pick this repository and the `main` branch, set the main file to `app/streamlit_app.py`, choose Python 3.12 under advanced settings and press **Deploy**. Set `MINIGPT_CKPT` to point the demo at another checkpoint.

## How it works

```mermaid
flowchart LR
    A[characters] --> B[token embedding + position embedding]
    B --> C["Block × n_layer<br/>x + Attention(LayerNorm(x))<br/>x + MLP(LayerNorm(x))"]
    C --> D[LayerNorm]
    D --> E["linear head<br/>(tied to token embedding)"]
    E --> F[softmax over next character]
```

Each attention head computes `softmax(QKᵀ / √d) V` with a causal mask, so position *t* can only see positions ≤ *t*. Training minimises the cross-entropy of predicting every next character in a 256-character window at once. Generation feeds the model its own output one character at a time; the key/value cache keeps the keys and values of earlier positions so each new step only computes one position.

A few choices worth knowing:

- **Pre-norm** (LayerNorm before attention and MLP) trains more stably than the original post-norm transformer.
- **Weight tying** shares the 65×384 embedding with the output head: fewer parameters, and usually a small gain in loss ([Press and Wolf, 2017](https://arxiv.org/abs/1608.05859)).
- **No weight decay on biases and LayerNorm gains**, as in GPT-2 and most modern recipes.
- **The cache slides**: positions are learned absolute embeddings, so when the window moves the cache is rebuilt rather than shifted.

## Tests

```bash
pytest -q                 # 24 unit tests: model, sampling, data, config, training, checkpoints
pytest -q app/test_app.py # 8 Streamlit tests (needs streamlit)
ruff check .
```

The model tests check properties rather than snapshots: causality (changing a future token never changes earlier logits), agreement between the fused and explicit attention paths, cached and uncached decoding giving identical output, the initial loss being close to ln(vocab), and the model memorising a single batch.

## Project layout

```text
minigpt/
  model.py       GPT, attention, MLP, KV cache, sampling
  train.py       training loop
  sample.py      text generation CLI
  data.py        dataset download, tokenisation, batches
  tokenizer.py   character and BPE tokenisers
  config.py      dataclasses and TOML presets with --set overrides
  utils.py       device, precision, LR schedule, checkpoints
  viz.py         loss and attention plots
configs/         CPU, GPU and BPE presets
app/             Streamlit demo and its tests
scripts/         checkpoint export, attention probe, KV cache benchmark
docs/            design review of the demo
checkpoints/     bundled 0.8M-parameter model
tests/           pytest suite
```

## References

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017.
- Radford et al., [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2), 2019.
- Andrej Karpathy, [nanoGPT](https://github.com/karpathy/nanoGPT) and the [char-rnn](https://github.com/karpathy/char-rnn) Tiny Shakespeare dataset. This project follows the same ideas but is written independently.
- Holtzman et al., [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (nucleus sampling), 2019.

## Licence

MIT. Tiny Shakespeare is public-domain text.
