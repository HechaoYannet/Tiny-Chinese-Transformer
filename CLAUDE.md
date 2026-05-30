# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

Use conda environment `tct` for all Python commands. Activate with `conda activate tct`.

## Commands

Training:
```bash
# === 字符级（默认）===
# 从零训练 3 epoch
python TrainingForTransformer_epoch.py --epochs 3
# 从 checkpoint 续训
python TrainingForTransformer_epoch.py --epochs 10 --resume checkpoints/transformer_epoch_003.pth
# 仅模型权重续训（需手动指定起始 epoch）
python TrainingForTransformer_epoch.py --epochs 10 --resume checkpoints/transformer_model.pth --start-epoch 3

# === BPE 训练 ===
# 1. 先训练 BPE tokenizer（只需一次）
python scripts/train_bpe_tokenizer.py --vocab_size 4000
# 2. 用 BPE 训练模型
python TrainingForTransformer_epoch.py --epochs 20 --tokenizer bpe
# 3. 续训
python TrainingForTransformer_epoch.py --epochs 30 --resume checkpoints/transformer_epoch_020.pth --tokenizer bpe
```

Inference:
```bash
# 字符级
python generate.py --prompt "今天" --max_new_tokens 300
python generate.py --prompt "大学生活" --temperature 0.8 --top_k 40 --max_new_tokens 300
python generate.py --interactive          # 交互模式，每次生成自动保存
python generate.py --prompt "测试" --no-save  # 不保存到 experiment/

# BPE（从 checkpoint 自动检测 tokenizer 类型）
python generate.py --prompt "今天" --checkpoint checkpoints/transformer_best.pth
python generate.py --prompt "在吗" --temperature 0.8 --checkpoint checkpoints/transformer_epoch_020.pth
```

最佳推理参数：字符级 `--temperature 0.6 --top_k 40`；BPE `--temperature 0.8 --top_k 40`。

## Architecture

Character-level Chinese GPT-like language model from scratch, trainable on RTX 4060.

**Data flow:**
1. Raw `.txt` files in `TrainingData/` → merged. Character-level: sorted to build char vocab. BPE: tokenized via sentencepiece.
2. `TextDataset` (DataLoader.py) converts text to token ID sequences; each sample is `block_size` input tokens → targets shifted right by 1
3. `Transformer` (model.py): token embedding + learned position embedding → N× TransformerBlock (pre-norm, GELU FFN) → LayerNorm → linear head
4. Training: CrossEntropyLoss(label_smoothing=0.1) + AdamW + LR warmup + cosine annealing + AMP mixed precision + gradient clipping
5. Generation: autoregressive, stops on EOS token (U+E000, or BPE eos_id)

**Key files:**
- `model.py` — full model: TokenEmbedding, PositionalEncoding, MultiHeadSelfAttention (Flash Attention via SDPA), FeedForward(GELU), TransformerBlock (pre-norm), TransformerLM, Transformer
- `DataLoader.py` — `TextDataset` + char-level vocab + BPE tokenizer loading/encoding
- `TrainingForTransformer_epoch.py` — main training script, supports `--tokenizer bpe` for BPE mode
- `generate.py` — inference, auto-detects BPE from checkpoint metadata
- `scripts/train_bpe_tokenizer.py` — train sentencepiece BPE tokenizer on TrainingData
- `scripts/process_groupchat.py` — WeChat group chat CSV → anonymized training `.txt` files
- `scripts/process_wechat.py` — WeChat personal chat CSV → anonymized training `.txt` files
- `scripts/analyze_checkpoints.py` — automated checkpoint testing + chart generation
- `docs/experiment.md` — complete experimental archive (all runs, metrics, conclusions)
- `docs/analysis_report.md` — 20-epoch multi-prompt benchmark analysis with charts

**Key files:**
- `model.py` — full model: TokenEmbedding, PositionalEncoding, MultiHeadSelfAttention (Flash Attention via SDPA), FeedForward(GELU), TransformerBlock (pre-norm), TransformerLM, Transformer
- `DataLoader.py` — `TextDataset` + shared `EOS_CHAR` constant + `build_vocab`/`encode_text` helpers
- `TrainingForTransformer_epoch.py` — main training script with AMP, label smoothing, LR warmup+cosine annealing, resume support, VRAM monitoring, full checkpoint saves
- `generate.py` — inference with EOS stopping, temperature/top-k sampling, auto architecture detection from checkpoint, interactive mode, auto-save to `experiment/`
- `scripts/process_groupchat.py` — WeChat group chat CSV → anonymized training `.txt` files
- `scripts/process_wechat.py` — WeChat personal chat CSV → anonymized training `.txt` files
- `scripts/analyze_checkpoints.py` — automated checkpoint testing + chart generation
- `docs/experiment.md` — complete experimental archive (all runs, metrics, conclusions)
- `docs/analysis_report.md` — 20-epoch multi-prompt benchmark analysis with charts

Default hyperparameters: n_embd=384, n_heads=6, n_layers=12, block_size=256, batch_size=64, lr=3e-4, label_smoothing=0.1, warmup=500 steps. Attention uses PyTorch SDPA (Flash Attention). Model: ~22.7M params.

Training optimizations: AMP mixed precision, fused AdamW, TF32 matmul (`set_float32_matmul_precision('high')`), cuDNN benchmark, multi-worker data loading (num_workers=4, prefetch_factor=2).

## Current state

Training data: ~93K chars, 82 files (Wikipedia + Lu Xun short stories + AI-generated essays). BPE vocab: 4000 tokens. Model: 8.77M params. VRAM: 272MB steady, 2185MB peak. Training: ~14.3 it/s, ~1.5 min/epoch (1,138 steps).

WeChat data processing scripts (`scripts/process_groupchat.py`, `scripts/process_wechat.py`) are retained for future chat-model experiments. Current training excludes all chat data.

Generation produces Lu Xun-style prose with Wikipedia/essay influences. See `docs/experiment.md` and `docs/analysis_report.md` for full history.

## Important constraints

- **Char-level**: Vocab is NOT saved in checkpoints. `generate.py` rebuilds from `TrainingData/*.txt`. Same data must be present for inference.
- **BPE**: Tokenizer model (`tokenizer.model`) must be present for inference. Path saved in checkpoint metadata. `generate.py` auto-detects BPE from checkpoint.
- `generate.py` auto-detects model architecture (layers, embedding dim) from checkpoint weights. CLI `--n_layers`/`--n_embd` flags are fallbacks.
- Checkpoints at `checkpoints/transformer_epoch_*.pth` are full training state (model+optimizer+scheduler+metadata+tokenizer). `transformer_best.pth` and `transformer_model.pth` are model weights only.
- Training data and checkpoints are gitignored.
- `block_size=256` limits context window. BPE doubles effective context vs char-level at the same block_size.
- EOS character is U+E000 (Private Use Area), auto-appended after each file during training. BPE learns this as a distinct token.
