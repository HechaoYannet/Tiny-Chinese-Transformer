# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Use conda environment `tct` for all Python commands. Activate with `conda activate tct`.

## Commands

Training:
```bash
# 从零训练 3 epoch
python TrainingForTransformer_epoch.py --epochs 3
# 目标 10 epoch
python TrainingForTransformer_epoch.py --epochs 10
# 从 checkpoint 续训
python TrainingForTransformer_epoch.py --epochs 10 --resume checkpoints/transformer_epoch_003.pth
# 仅模型权重续训（需手动指定起始 epoch）
python TrainingForTransformer_epoch.py --epochs 10 --resume checkpoints/transformer_model.pth --start-epoch 3
```

Inference:
```bash
python generate.py --prompt "今天" --max_new_tokens 300
python generate.py --prompt "大学生活" --temperature 0.8 --top_k 40 --max_new_tokens 300
python generate.py --interactive          # 交互模式，每次生成自动保存
python generate.py --prompt "测试" --no-save  # 不保存到 experiment/
```

最佳推理参数：`--temperature 0.6 --top_k 40`（低温下输出最连贯的鲁迅风格）

## Architecture

Character-level Chinese GPT-like language model from scratch, trainable on RTX 4060.

**Data flow:**
1. Raw `.txt` files in `TrainingData/` → merged, sorted to build character vocab
2. `TextDataset` (DataLoader.py) converts text to token ID sequences; each sample is `block_size` input chars → targets shifted right by 1
3. `Transformer` (TransformsFor4060.py): token embedding + learned position embedding → N× TransformerBlock (pre-norm, GELU FFN) → LayerNorm → linear head
4. Training: CrossEntropyLoss(label_smoothing=0.1) + AdamW + LR warmup + cosine annealing + AMP mixed precision + gradient clipping
5. Generation: autoregressive, stops on EOS token (U+E000)

**Key files:**
- `DataLoader.py` — `TextDataset` + shared `EOS_CHAR` constant
- `TransformsFor4060.py` — full model: TokenEmbedding, PositionalEncoding, MultiHeadSelfAttention, FeedForward(GELU), TransformerBlock, TransformerLM, Transformer
- `TrainingForTransformer_epoch.py` — main training script with AMP, label smoothing, LR warmup, resume support, full checkpoint saves
- `generate.py` — inference with EOS stopping, temperature/top-k sampling, auto-save to `experiment/`
- `experiment.md` — complete experimental archive (all runs, metrics, conclusions)

**Training scripts (historical):**
- `TrainingForTransformer.py` — earliest version (max_iters = full dataloader passes, very slow)
- `TrainingForTransformer_progress.py` — tqdm, per-step iteration, periodic sampling

Default hyperparameters: n_embd=256, n_heads=4, n_layers=4, block_size=128, batch_size=32, lr=3e-4, label_smoothing=0.1, warmup=500 steps.

## Current state

Training data: ~93K chars, 82 files (2 original + 12 AI-generated + 50 Wikipedia + 18 Lu Xun short stories). Vocab size: 3017 chars. Model: 4.74M params.

Generation at temperature=0.6 produces coherent Lu Xun-style prose. EOS triggers ~1200 chars. See `experiment.md` for full history.

## Important constraints

- Vocab is NOT saved in checkpoints. `generate.py` rebuilds from `TrainingData/*.txt`. Same data must be present for inference.
- Checkpoints at `checkpoints/transformer_epoch_*.pth` are full training state (model+optimizer+scheduler+metadata). `transformer_best.pth` and `transformer_model.pth` are model weights only.
- Training data and checkpoints are gitignored.
- Character-level model — vocab is `sorted(set(text))` over all training chars.
- `block_size=128` limits context window.
- EOS character is U+E000 (Private Use Area), auto-appended after each file during training.
