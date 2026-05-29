"""Character-level dataset for Transformer language model training."""

import torch
from torch.utils.data import Dataset, DataLoader

EOS_CHAR = ''  # Unicode Private Use Area — 文档结束标记


class TextDataset(Dataset):
    def __init__(self, token_ids, block_size):
        self.block_size = block_size
        self.data = token_ids

    def __len__(self):
        return max(0, len(self.data) - self.block_size)

    def __getitem__(self, idx):
        x = torch.tensor(self.data[idx:idx + self.block_size], dtype=torch.long)
        y = torch.tensor(self.data[idx + 1:idx + self.block_size + 1], dtype=torch.long)
        return x, y


def build_vocab(text):
    """从文本构建字符级词表。"""
    vocab = sorted(set(text))
    char_to_idx = {ch: idx for idx, ch in enumerate(vocab)}
    idx_to_char = {idx: ch for idx, ch in enumerate(vocab)}
    return vocab, char_to_idx, idx_to_char


def encode_text(text, char_to_idx):
    """字符文本 → token ID 列表。"""
    return [char_to_idx[ch] for ch in text]


def get_dataloader(token_ids, block_size, batch_size, shuffle=True):
    dataset = TextDataset(token_ids, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=True)
