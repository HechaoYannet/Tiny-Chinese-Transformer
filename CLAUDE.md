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
- `DataLoader.py` — `TextDataset` + shared `EOS_CHAR` constant + `build_vocab`/`encode_text` helpers
- `TransformsFor4060.py` — full model: TokenEmbedding, PositionalEncoding, MultiHeadSelfAttention (Flash Attention via SDPA), FeedForward(GELU), TransformerBlock (pre-norm), TransformerLM, Transformer
- `TrainingForTransformer_epoch.py` — main training script with AMP, label smoothing, LR warmup+cosine annealing, resume support, VRAM monitoring, full checkpoint saves
- `generate.py` — inference with EOS stopping, temperature/top-k sampling, auto architecture detection from checkpoint, interactive mode, auto-save to `experiment/`
- `process_groupchat.py` — WeChat group chat CSV → anonymized training `.txt` files
- `process_wechat.py` — WeChat personal chat CSV → anonymized training `.txt` files
- `experiment.md` — complete experimental archive (all runs, metrics, conclusions)
- `docs/analysis_report.md` — 20-epoch multi-prompt benchmark analysis with charts
- `docs/analyze_checkpoints.py` — automated checkpoint testing + chart generation

**Training scripts (historical):**
- `TrainingForTransformer.py` — earliest version (max_iters = full dataloader passes, very slow)
- `TrainingForTransformer_progress.py` — tqdm, per-step iteration, periodic sampling

Default hyperparameters: n_embd=256, n_heads=4, n_layers=8, block_size=256, batch_size=32, lr=3e-4, label_smoothing=0.1, warmup=500 steps. Attention uses PyTorch SDPA (Flash Attention).

## Current state

Training data: ~675K chars, 348 files (group chat + personal chat + Wikipedia + Lu Xun short stories). Vocab size: 4648 chars. Model: 8.77M params. VRAM: 223MB steady, 1231MB peak.

WeChat data processing scripts (`process_groupchat.py`, `process_wechat.py`) convert CSV exports to anonymized training `.txt` files.

Generation at temperature=0.6 produces coherent Lu Xun-style prose; at 0.8-0.9 produces realistic group-chat dialog. EOS stops generation. See `experiment.md` and `docs/analysis_report.md` for full history.

## Important constraints

- Vocab is NOT saved in checkpoints. `generate.py` rebuilds from `TrainingData/*.txt`. Same data must be present for inference.
- `generate.py` auto-detects model architecture (layers, embedding dim) from checkpoint weights. CLI `--n_layers`/`--n_embd` flags are fallbacks.
- Checkpoints at `checkpoints/transformer_epoch_*.pth` are full training state (model+optimizer+scheduler+metadata). `transformer_best.pth` and `transformer_model.pth` are model weights only.
- Training data and checkpoints are gitignored.
- Character-level model — vocab is `sorted(set(text))` over all training chars.
- `block_size=256` limits context window.
- EOS character is U+E000 (Private Use Area), auto-appended after each file during training.
