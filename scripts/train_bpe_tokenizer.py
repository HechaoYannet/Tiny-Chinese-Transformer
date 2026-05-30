"""Train BPE tokenizer on TrainingData/*.txt via sentencepiece.

Usage:
    python scripts/train_bpe_tokenizer.py              # default vocab_size=4000
    python scripts/train_bpe_tokenizer.py --vocab_size 8000
"""

import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "TrainingData"
OUTPUT_PATH = PROJECT_ROOT / "tokenizer.model"


def collect_training_text(data_dir):
    """Merge all .txt files for sentencepiece training."""
    txt_files = sorted(p for p in data_dir.iterdir() if p.suffix == ".txt")
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")
    text = ""
    for p in txt_files:
        text += p.read_text(encoding="utf-8")
    return text, len(text), len(txt_files)


def train_bpe(text, output_path, vocab_size):
    """Train a sentencepiece BPE model and save it."""
    import sentencepiece as spm

    # sentencepiece needs a text file as input
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write(text)
        temp_path = f.name

    try:
        spm.SentencePieceTrainer.Train(
            input=temp_path,
            model_prefix=str(output_path.with_suffix("")),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=0.9995,
            input_sentence_size=1000000,
            max_sentence_length=4096,
            split_digits=True,
            byte_fallback=True,
            add_dummy_prefix=False,
            remove_extra_whitespaces=False,
            allow_whitespace_only_pieces=False,
            user_defined_symbols=[''],  # U+E000 作为独立 EOS token
            unk_id=0,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
        )
    finally:
        Path(temp_path).unlink(missing_ok=True)

    # Load to verify and report
    sp = spm.SentencePieceProcessor()
    sp.Load(str(output_path))
    return sp


def main():
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer on TrainingData/*.txt")
    parser.add_argument("--vocab_size", type=int, default=4000)
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else DATA_DIR

    print(f"Collecting text from: {data_dir}")
    text, total_chars, num_files = collect_training_text(data_dir)
    print(f"  {num_files} files, {total_chars:,} chars")

    print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size})...")
    sp = train_bpe(text, OUTPUT_PATH, args.vocab_size)
    print(f"  Vocab size: {sp.GetPieceSize()}")
    print(f"  Saved: {OUTPUT_PATH}")

    # Compression test
    ids = sp.EncodeAsIds(text)
    compression = total_chars / max(len(ids), 1)
    print(f"\nCompression: {total_chars:,} chars → {len(ids):,} tokens ({compression:.1f}x)")

    # Find EOS_CHAR token — U+E000 (Private Use Area), used as document-end marker
    eos_char = ''
    eos_ids = sp.EncodeAsIds(eos_char)
    eos_id = sp.PieceToId(eos_char)
    print(f"EOS token (U+E000): id={eos_id}, encode_as_ids={eos_ids}")


if __name__ == "__main__":
    main()
