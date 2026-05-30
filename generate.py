"""
独立文本生成脚本
================

运行方式：
    cd /home/song_eason
    python -m Transformers.generate --prompt "今天" --max_new_tokens 300

也可以不写 --prompt，让脚本在终端里等待你输入：
    python -m Transformers.generate --max_new_tokens 300

如果想连续测试多个 prompt：
    python -m Transformers.generate --interactive

这个文件只负责“推理/生成”，不负责训练。它会：
  1. 读取 Transformers/TrainingData 里的训练文本，重建训练时使用的字符表；
  2. 加载 Transformers/checkpoints/transformer_best.pth；
  3. 根据 prompt 自回归地生成新字符；
  4. 把完整文本打印到终端。

注意：你的模型是字符级语言模型，所以 vocab 是从训练文本里的“字符集合”
构造出来的。生成脚本必须用和训练时相同的文本、相同的排序方式来重建字符表，
否则 checkpoint 里的 token id 和实际字符会对不上。
"""

import argparse
import sys
import re
from datetime import datetime
from pathlib import Path

import torch

# 本文件路径：/home/song_eason/Transformers/generate.py
# PROJECT_ROOT 应该是 /home/song_eason，这样才能用 python -m Transformers.generate
# 的包导入方式稳定找到 Transformers 目录。
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DataLoader import (
    TextDataset, build_vocab, EOS_CHAR,
    load_bpe_tokenizer, encode_bpe, decode_bpe,
)
from model import Transformer


# 这些默认超参数必须和 TrainingForTransformer_epoch.py 训练时保持一致。
# checkpoint 只保存了权重，没有保存完整配置，所以推理时需要重新创建同结构模型。
DEFAULT_BLOCK_SIZE = 256
DEFAULT_N_HEADS = 4
DEFAULT_N_LAYERS = 4
DEFAULT_N_EMBD = 256

DEFAULT_DATA_DIR = PROJECT_ROOT / "TrainingData"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints"  # auto-detect from latest experiment
EXPERIMENT_DIR = PROJECT_ROOT / "experiment"
TOKENIZER_MODEL = PROJECT_ROOT / "tokenizer.model"


def parse_args():
    """解析命令行参数，让同一个脚本可以方便测试不同 prompt 和采样设置。"""
    parser = argparse.ArgumentParser(description="Generate text with the trained small GPT-like Transformer.")
    parser.add_argument("--prompt", type=str, default=None, help="生成的起始文本；不传时会在终端交互输入。")
    parser.add_argument("--max_new_tokens", type=int, default=300, help="最多新生成多少个字符。")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="要加载的模型权重路径。")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR, help="训练文本所在目录，用于重建字符表。")
    parser.add_argument("--block_size", type=int, default=DEFAULT_BLOCK_SIZE, help="上下文窗口长度，需和训练一致。")
    parser.add_argument("--n_heads", type=int, default=DEFAULT_N_HEADS, help="注意力头数量，需和训练一致。")
    parser.add_argument("--n_layers", type=int, default=DEFAULT_N_LAYERS, help="Transformer block 层数，需和训练一致。")
    parser.add_argument("--n_embd", type=int, default=DEFAULT_N_EMBD, help="embedding 维度，需和训练一致。")
    parser.add_argument("--temperature", type=float, default=0.9, help="采样温度；越低越保守，越高越发散。")
    parser.add_argument("--top_k", type=int, default=40, help="只从概率最高的 k 个字符中采样；设为 0 表示不限制。")
    parser.add_argument("--seed", type=int, default=None, help="随机种子；设置后可复现同样的生成结果。")
    parser.add_argument("--interactive", action="store_true", help="进入连续交互模式，可以反复输入 prompt。")
    parser.add_argument("--no-save", action="store_true", help="不保存生成结果到 experiment 目录。")
    parser.add_argument("--tokenizer", type=str, default=None, help="BPE tokenizer 模型路径；'bpe' 使用默认，留空自动从 checkpoint 检测")
    return parser.parse_args()


def read_training_text(data_dir):
    """按训练脚本相同方式合并所有 .txt 文件，重建字符表。"""
    if not data_dir.exists():
        raise FileNotFoundError(f"Training data folder not found: {data_dir}")

    txt_files = sorted(p for p in data_dir.iterdir() if p.suffix == ".txt")
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in: {data_dir}")

    all_text = ""
    for path in txt_files:
        all_text += path.read_text(encoding="utf-8") + "\n" + EOS_CHAR
    return all_text


def clean_state_dict(state_dict):
    """兼容 torch.compile 保存出来的 _orig_mod. 前缀。"""
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        cleaned[key] = value
    return cleaned


def resolve_checkpoint(checkpoint_arg):
    """解析 checkpoint 路径：目录→best.pth，文件→直接使用，默认→最新实验。"""
    if checkpoint_arg.is_dir():
        best = checkpoint_arg / "best.pth"
        if best.exists():
            return best
        # 尝试找最新的 epoch
        epochs = sorted(checkpoint_arg.glob("epoch_*.pth"))
        if epochs:
            return epochs[-1]
        raise FileNotFoundError(f"No checkpoint found in: {checkpoint_arg}")
    if checkpoint_arg.exists():
        return checkpoint_arg
    # 默认：找 checkpoints 下最新实验目录
    exp_dirs = sorted([d for d in PROJECT_ROOT.glob("checkpoints/*/") if d.is_dir()], reverse=True)
    for exp_dir in exp_dirs:
        best = exp_dir / "best.pth"
        if best.exists():
            print(f"Auto-detected checkpoint: {best}")
            return best
    raise FileNotFoundError(f"No checkpoint found at: {checkpoint_arg}")


def load_model(checkpoint_path, args, vocab_size, device):
    """创建模型并加载 checkpoint——架构参数和 tokenizer 从 checkpoint 自动推断。

    Returns:
        (model, tokenizer_info) where tokenizer_info is dict or None for char-level.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    metadata = checkpoint if isinstance(checkpoint, dict) else {}

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    state_dict = clean_state_dict(state_dict)

    # 从 checkpoint 自动推断架构参数
    ckpt_vocab_size = state_dict["token_embedding.weight"].shape[0]
    ckpt_n_embd = state_dict["token_embedding.weight"].shape[1]
    ckpt_n_layers = len([k for k in state_dict if k.startswith("layers.") and k.endswith(".ln1.weight")])
    ckpt_n_heads = args.n_heads

    if ckpt_vocab_size != vocab_size:
        raise ValueError(
            f"Vocab size mismatch: checkpoint has {ckpt_vocab_size}, "
            f"but TrainingData builds {vocab_size}. "
            "Use the exact same training text files as the checkpoint."
        )

    model = Transformer(
        vocab_size=vocab_size,
        n_embd=ckpt_n_embd,
        n_heads=ckpt_n_heads,
        n_layers=ckpt_n_layers,
    ).to(device)

    model.load_state_dict(state_dict)
    model.eval()

    tokenizer_info = None
    if metadata.get("tokenizer_type") == "bpe":
        tokenizer_info = {"type": "bpe", "path": metadata.get("tokenizer_path")}

    tokenizer_tag = "BPE" if tokenizer_info else "char"
    print(f"Model: {ckpt_n_layers} layers, {ckpt_n_embd}d, {ckpt_n_heads} heads, {ckpt_vocab_size} vocab ({tokenizer_tag})")
    return model, tokenizer_info


def encode_prompt(prompt, char_to_idx):
    """把 prompt 中转成 token ID 列表。"""
    ids = [char_to_idx[ch] for ch in prompt if ch in char_to_idx]
    if not ids:
        print("Warning: prompt has no known characters; falling back to token id 0.")
        ids = [0]
    return ids


def sample_next_id(logits, temperature, top_k):
    """根据最后一个位置的 logits 采样下一个 token id。"""
    if temperature <= 0:
        # temperature <= 0 时不随机采样，直接取概率最大的字符。
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k and top_k > 0:
        # 只保留概率最高的 top_k 个候选，其余候选设为 -inf。
        # 这样能减少完全乱跳的字符，让短文本更稳定。
        k = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k)
        cutoff = values[:, [-1]]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_text(model, device, prompt, char_to_idx, idx_to_char,
                  max_new_tokens, temperature, top_k,
                  bpe_sp=None, eos_id=-1):
    """自回归生成文本，检测 EOS 停止。支持字符级和 BPE 两种模式。"""
    # Encode prompt
    if bpe_sp is not None:
        ids = encode_bpe(bpe_sp, prompt)
    else:
        ids = encode_prompt(prompt, char_to_idx)
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -DEFAULT_BLOCK_SIZE:]
        logits = model(idx_cond)
        last_logits = logits[:, -1, :]
        next_id = sample_next_id(last_logits, temperature=temperature, top_k=top_k)
        idx = torch.cat([idx, next_id], dim=1)
        if next_id.item() == eos_id:
            break

    # Decode
    if bpe_sp is not None:
        output = decode_bpe(bpe_sp, idx[0].tolist())
    else:
        output = "".join(idx_to_char.get(int(i), "") for i in idx[0].tolist())
    return output.replace(EOS_CHAR, "")


def save_generation(prompt, generated, args, ckpt_name):
    """将生成结果保存到 experiment 目录。"""
    EXPERIMENT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_prompt = re.sub(r'[\\/:*?"<>|\s]', '_', prompt)[:30]
    filename = f"{timestamp}_{safe_prompt}.txt"
    filepath = EXPERIMENT_DIR / filename

    checkpoint_name = ckpt_name
    content = (
        f"# Generation Record\n"
        f"# Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"# Checkpoint: {checkpoint_name}\n"
        f"# Temperature: {args.temperature}\n"
        f"# Top-k: {args.top_k}\n"
        f"# Max new tokens: {args.max_new_tokens}\n"
        f"# Seed: {args.seed}\n"
        f"# Prompt: {prompt}\n\n"
        f"{generated}\n"
    )
    filepath.write_text(content, encoding="utf-8")
    print(f"[Saved] {filepath}")


def main():
    args = parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 解析 checkpoint 路径 ───────────────────────────────────────
    checkpoint_path = resolve_checkpoint(args.checkpoint)

    # ── 判断 tokenizer 类型 ──────────────────────────────────────────
    bpe_sp = None
    eos_id = -1
    char_to_idx = None

    # 先从 checkpoint 读取 metadata 判断 tokenizer 类型
    ckpt_raw = torch.load(checkpoint_path, map_location="cpu")
    ckpt_metadata = ckpt_raw if isinstance(ckpt_raw, dict) else {}
    use_bpe = (ckpt_metadata.get("tokenizer_type") == "bpe")

    if args.tokenizer == "bpe" or (args.tokenizer is None and use_bpe):
        # 确定 tokenizer 路径
        if args.tokenizer == "bpe" or not ckpt_metadata.get("tokenizer_path"):
            tok_path = PROJECT_ROOT / "tokenizer.model"
        else:
            tok_path = Path(ckpt_metadata["tokenizer_path"])
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer not found: {tok_path}")
        bpe_sp, eos_id = load_bpe_tokenizer(str(tok_path))
        vocab_size = bpe_sp.GetPieceSize()
        idx_to_char = None
        print(f"Tokenizer: BPE ({tok_path}), vocab: {vocab_size}")
    else:
        text = read_training_text(args.data_dir)
        vocab, char_to_idx, idx_to_char = build_vocab(text)
        vocab_size = len(vocab)
        eos_id = char_to_idx.get(EOS_CHAR, -1)
        print(f"Tokenizer: char-level, vocab: {vocab_size}")

    model, tokenizer_info = load_model(checkpoint_path, args, vocab_size, device)

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Vocab size: {vocab_size}")

    if args.interactive:
        print("Interactive mode. 输入空行或 Ctrl-D 退出。")
        while True:
            try:
                prompt = input("\nPrompt> ").strip()
            except EOFError:
                print()
                break

            if not prompt:
                break

            generated = generate_text(
                model=model,
                device=device,
                prompt=prompt,
                char_to_idx=char_to_idx,
                idx_to_char=idx_to_char,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                bpe_sp=bpe_sp,
                eos_id=eos_id,
            )

            print("=" * 60)
            print(generated)
            if not args.no_save:
                save_generation(prompt, generated, args, checkpoint_path.name)
        return

    if args.prompt is None:
        args.prompt = input("Prompt> ").strip()
        if not args.prompt:
            raise ValueError("Prompt cannot be empty.")

    generated = generate_text(
        model=model,
        device=device,
        prompt=args.prompt,
        char_to_idx=char_to_idx,
        idx_to_char=idx_to_char,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        bpe_sp=bpe_sp,
        eos_id=eos_id,
    )

    print(f"Prompt: {args.prompt}")
    print("=" * 60)
    print(generated)
    if not args.no_save:
        save_generation(args.prompt, generated, args)


if __name__ == "__main__":
    main()
