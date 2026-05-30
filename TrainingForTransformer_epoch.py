"""
TrainingForTransformer_epoch.py
================================
基于 TrainingForTransformer_progress.py 改进：
  1. 改按 epoch 训练（可配置训练轮数）
  2. 保留 tqdm 进度条
  3. 保留定期生成样本文本
  4. 保留 checkpoint 保存
  5. 增加验证集评估 & 最佳模型保存
  6. 增加学习率调度（CosineAnnealing）
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# ---------- 修正项目根目录 ----------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from model import Transformer, TransformerLM
from DataLoader import (
    TextDataset, build_vocab, encode_text, EOS_CHAR,
    load_bpe_tokenizer, encode_bpe, decode_bpe,
)

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


# ======================== 工具函数 ========================

def count_parameters(model):
    """统计可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def generate_sample(model, block_size, device, idx_to_char, char_to_idx,
                    prompt="今天", max_new_tokens=120, bpe_sp=None, eos_id=-1):
    """从给定 prompt 出发，用模型生成一段文本。支持字符级和 BPE 两种模式。"""
    model.eval()

    # Encode prompt
    if bpe_sp is not None:
        ids = encode_bpe(bpe_sp, prompt)
    else:
        ids = [char_to_idx[ch] for ch in prompt if ch in char_to_idx]
    if not ids:
        ids = [0]

    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if next_id.item() == eos_id:
            break

    # Decode
    if bpe_sp is not None:
        text = decode_bpe(bpe_sp, idx[0].tolist())
    else:
        text = "".join(idx_to_char.get(int(i), "") for i in idx[0].tolist())
    model.train()
    return text


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, max_batches=20):
    """在验证集上计算平均 loss"""
    model.eval()
    total_loss = 0.0
    count = 0
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        inputs, targets = batch
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs.reshape(-1, outputs.size(-1)), targets.reshape(-1))
        total_loss += loss.item()
        count += 1
    model.train()
    return total_loss / max(count, 1)


# ======================== 主函数 ========================

def main():
    parser = argparse.ArgumentParser(description="Train the Tiny Chinese Transformer.")
    parser.add_argument("--epochs", type=int, default=3, help="训练总轮数（从零训练时）或目标轮数（续训时）")
    parser.add_argument("--resume", type=str, default=None, help="从指定 checkpoint 续训（路径或实验目录）")
    parser.add_argument("--start-epoch", type=int, default=0, help="续训时的起始 epoch（仅模型权重 checkpoint 需要手动指定）")
    parser.add_argument("--tokenizer", type=str, default=None, help="BPE tokenizer 模型路径；'bpe' 使用默认 tokenizer.model")
    parser.add_argument("--exp-name", type=str, default=None, help="实验名称；留空则自动生成")
    args_cli = parser.parse_args()

    # ---------- 超参数 ----------
    block_size = 256
    batch_size = 64
    n_embd = 384
    n_heads = 6
    n_layers = 12
    learning_rate = 3e-4
    val_split = 0.05               # 验证集比例
    target_epochs = args_cli.epochs  # 目标总轮数
    log_interval = 50              # 每 N 步输出一次 loss
    sample_epochs = 2              # 每 N 个 epoch 生成一次样本
    save_epochs = 1                # 每 N 个 epoch 保存一次 checkpoint（续训时每 epoch 存）

    # ---------- 路径准备 ----------
    data_dir = PROJECT_ROOT / "TrainingData"
    # 实验目录：checkpoints/{exp_name}/
    if args_cli.exp_name:
        exp_name = args_cli.exp_name
    else:
        tok_tag = "bpe" if args_cli.tokenizer else "char"
        exp_name = f"{tok_tag}_L{n_layers}_D{n_embd}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    save_dir = PROJECT_ROOT / "checkpoints" / exp_name
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Experiment: {exp_name}")
    print(f"Save dir:   {save_dir}")

    if not data_dir.exists():
        raise FileNotFoundError(f"Folder '{data_dir}' not found! Please create it and add .txt files.")

    txt_files = sorted([p for p in data_dir.iterdir() if p.suffix == ".txt"])
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in '{data_dir}'!")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data dir:    {data_dir}")
    print(f"Found {len(txt_files)} .txt files:")
    for p in txt_files:
        print(f"  - {p.name}")

    # 合并所有训练文本 + EOS 标记
    all_text = ""
    for p in txt_files:
        all_text += p.read_text(encoding="utf-8") + "\n" + EOS_CHAR
    print(f"Total text length: {len(all_text)} characters (including EOS markers)")

    # ── 词表构建（字符级 or BPE）──────────────────────────────────────
    tokenizer_path = None
    bpe_sp = None

    if args_cli.tokenizer:
        if args_cli.tokenizer == "bpe":
            tokenizer_path = str(PROJECT_ROOT / "tokenizer.model")
        else:
            tokenizer_path = args_cli.tokenizer
        if not Path(tokenizer_path).exists():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

        bpe_sp, eos_id = load_bpe_tokenizer(tokenizer_path)
        vocab_size = bpe_sp.GetPieceSize()
        all_ids = encode_bpe(bpe_sp, all_text)
        char_to_idx = None  # BPE 不使用字符级映射
        idx_to_char = None
        print(f"Tokenizer: BPE ({tokenizer_path}), vocab: {vocab_size}, tokens: {len(all_ids)}")
        compression = len(all_text) / max(len(all_ids), 1)
        print(f"Compression ratio: {compression:.1f}x")
    else:
        vocab, char_to_idx, idx_to_char = build_vocab(all_text)
        vocab_size = len(vocab)
        all_ids = encode_text(all_text, char_to_idx)
        eos_id = char_to_idx.get(EOS_CHAR, -1)
        print(f"Tokenizer: char-level, vocab: {vocab_size}, tokens: {len(all_ids)}")

    # ---------- 设备 ----------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        # 训练性能优化
        torch.set_float32_matmul_precision('high')  # TF32 加速 matmul（Ada Lovelace 支持）
        torch.backends.cudnn.benchmark = True        # cuDNN 自动调优（固定输入尺寸）

    # ---------- 数据集 & DataLoader ----------
    full_dataset = TextDataset(all_ids, block_size)

    # 划分训练集 / 验证集
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    total_steps_per_epoch = len(train_loader)

    print(f"Vocab size:          {vocab_size}")
    print(f"Train samples:       {train_size}")
    print(f"Val samples:         {val_size}")
    print(f"Steps per epoch:     {total_steps_per_epoch}")
    print(f"Target epochs:       {target_epochs}")

    # ---------- 模型 ----------
    model = Transformer(vocab_size, n_embd, n_heads, n_layers).to(device)
    print(f"Trainable params:    {count_parameters(model) / 1e6:.2f} M")

    # ---------- 优化器 & 调度器 & 损失函数 ----------
    total_steps = total_steps_per_epoch * target_epochs
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1,
                            fused=(device.type == "cuda"))

    # LR Warmup + CosineAnnealing
    warmup_steps = min(500, total_steps // 10)
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    # Label Smoothing 缓解过拟合
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # AMP 混合精度
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None

    # ---------- 训练状态 ----------
    model.train()
    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")

    # ---------- 续训逻辑 ----------
    if args_cli.resume:
        resume_path = Path(args_cli.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        print(f"\nResuming from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)

        if "model_state_dict" in ckpt:
            # 完整 checkpoint：恢复模型 + 优化器 + 调度器
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            global_step = ckpt["global_step"]
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            print(f"  [Full checkpoint] Loaded epoch {ckpt['epoch']}, step {global_step}")
        elif "token_embedding.weight" in ckpt:
            # 仅模型权重：加载权重，优化器/调度器从指定 epoch 重新开始
            model.load_state_dict(ckpt)
            if args_cli.start_epoch > 0:
                start_epoch = args_cli.start_epoch
            else:
                # 从文件名推测：transformer_epoch_NNN.pth
                import re
                m = re.search(r'epoch_(\d+)', str(resume_path))
                start_epoch = int(m.group(1)) if m else 1
            steps_done = total_steps_per_epoch * (start_epoch - 1)
            for _ in range(steps_done):
                scheduler.step()
            global_step = steps_done
            best_val_loss = float("inf")
            print(f"  [Model-only] Loaded weights, restarting optimizer from epoch {start_epoch}")
        else:
            raise ValueError("Unknown checkpoint format")
        print(f"  Starting from epoch {start_epoch}, step {global_step}, best_val_loss {best_val_loss:.4f}")

    print(f"\n{'='*50}")
    print(f"Start training: epoch {start_epoch} → {target_epochs}")
    print(f"Total steps: {total_steps} (current: {global_step})")
    print(f"{'='*50}\n")

    # ---------- Epoch 循环 ----------
    for epoch in range(start_epoch, target_epochs + 1):
        epoch_loss = 0.0
        batch_count = 0

        if tqdm is not None:
            pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{target_epochs}", dynamic_ncols=True, leave=True)
        else:
            pbar = train_loader

        for batch in pbar:
            global_step += 1
            inputs, targets = batch
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = model(inputs)
                    loss = criterion(outputs.reshape(-1, outputs.size(-1)), targets.reshape(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs.reshape(-1, outputs.size(-1)), targets.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            loss_val = loss.item()
            epoch_loss += loss_val
            batch_count += 1

            if tqdm is not None and isinstance(pbar, tqdm):
                lr_now = optimizer.param_groups[0]["lr"]
                mem_mb = torch.cuda.memory_allocated() / 1024**2
                pbar.set_postfix(loss=f"{loss_val:.4f}", lr=f"{lr_now:.2e}", vram=f"{mem_mb:.0f}MB")

            if global_step % log_interval == 0:
                avg_recent = epoch_loss / batch_count
                lr_now = optimizer.param_groups[0]["lr"]
                print(f"  Step {global_step:6d} | Epoch {epoch:3d}/{target_epochs} | "
                      f"loss = {avg_recent:.4f} | lr = {lr_now:.2e}")

        # ---- 每个 epoch 结束后的处理 ----
        avg_epoch_loss = epoch_loss / max(batch_count, 1)
        print(f"\n>>> Epoch {epoch:3d}/{target_epochs} finished, avg loss = {avg_epoch_loss:.4f}")

        # 验证集评估
        if len(val_loader) > 0:
            val_loss = evaluate(model, val_loader, criterion, device)
            peak_mb = torch.cuda.max_memory_allocated() / 1024**2
            cur_mb = torch.cuda.memory_allocated() / 1024**2
            print(f"    Val loss = {val_loss:.4f}  |  VRAM: {cur_mb:.0f}MB / peak {peak_mb:.0f}MB")
            torch.cuda.reset_peak_memory_stats()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = save_dir / "best.pth"
                best_ckpt = {"model_state_dict": model.state_dict()}
                if tokenizer_path:
                    best_ckpt["tokenizer_type"] = "bpe"
                    best_ckpt["tokenizer_path"] = tokenizer_path
                torch.save(best_ckpt, best_path)
                print(f"    New best model saved: {best_path}")

        # 定期生成样本
        if epoch % sample_epochs == 0:
            sample = generate_sample(model, block_size, device, idx_to_char, char_to_idx,
                                     prompt="今天", max_new_tokens=120,
                                     bpe_sp=bpe_sp, eos_id=eos_id)
            print("\n  ===== sample =====")
            print("  " + sample.replace("\n", "\n  "))
            print("  ==================\n")

        # 保存 epoch checkpoint（含优化器、调度器状态，支持续训）
        epoch_ckpt_path = save_dir / f"epoch_{epoch:03d}.pth"
        ckpt_data = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "vocab_size": vocab_size,
            "target_epochs": target_epochs,
            "block_size": block_size,
        }
        if tokenizer_path:
            ckpt_data["tokenizer_path"] = tokenizer_path
            ckpt_data["tokenizer_type"] = "bpe"
        torch.save(ckpt_data, epoch_ckpt_path)
        print(f"  Checkpoint saved: {epoch_ckpt_path}")

        print()

    # ---------- 训练完成 ----------
    final_path = save_dir / "final.pth"
    final_ckpt = {"model_state_dict": model.state_dict()}
    if tokenizer_path:
        final_ckpt["tokenizer_type"] = "bpe"
        final_ckpt["tokenizer_path"] = tokenizer_path
    torch.save(final_ckpt, final_path)
    print(f"Training complete! Final model saved to {final_path}")

    # 保存实验配置
    config = {
        "exp_name": exp_name,
        "model": {"n_layers": n_layers, "n_embd": n_embd, "n_heads": n_heads, "block_size": block_size},
        "training": {
            "batch_size": batch_size, "epochs": target_epochs, "lr": learning_rate,
            "label_smoothing": 0.1, "warmup_steps": warmup_steps,
        },
        "tokenizer": {"type": "bpe" if tokenizer_path else "char", "vocab_size": vocab_size},
        "results": {"final_train_loss": avg_epoch_loss, "best_val_loss": best_val_loss, "params_M": count_parameters(model) / 1e6},
    }
    if tokenizer_path:
        config["tokenizer"]["path"] = tokenizer_path
    config_path = save_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Config saved: {config_path}")


if __name__ == "__main__":
    main()