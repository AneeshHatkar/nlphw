import os
import re
from collections import Counter

import numpy as np
import nltk
from nltk.tokenize import word_tokenize
from torch.utils.data import Dataset, DataLoader
import torch

# Ensure tokenizer is available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


# --------------------------
# Dataset Class
# --------------------------

class IMDbDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )


# --------------------------
# Text Cleaning
# --------------------------

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# --------------------------
# Load Raw IMDb Files
# --------------------------

def load_imdb_split(root_dir, split="train"):
    """
    root_dir: folder containing 'aclImdb'
    split: 'train' or 'test'
    """
    base = os.path.join(root_dir, "aclImdb", split)

    texts = []
    labels = []

    for label_name, label_value in [("pos", 1), ("neg", 0)]:
        folder = os.path.join(base, label_name)

        for filename in os.listdir(folder):
            if not filename.endswith(".txt"):
                continue
            path = os.path.join(folder, filename)

            with open(path, "r", encoding="utf-8") as f:
                text = f.read()

            texts.append(clean_text(text))
            labels.append(label_value)

    return texts, labels


# Vocabulary Building

def build_vocab(texts, vocab_size=10000):
    counter = Counter()

    for txt in texts:
        tokens = word_tokenize(txt)
        counter.update(tokens)

    # Most common words (reserve 2 tokens)
    most_common = counter.most_common(vocab_size - 2)

    # PAD = 0, OOV = 1
    word2idx = {"<PAD>": 0, "<OOV>": 1}

    idx = 2
    for word, count in most_common:
        word2idx[word] = idx
        idx += 1

    return word2idx


# Convert Text to Sequences

def texts_to_sequences(texts, word2idx, max_len):
    sequences = []

    for txt in texts:
        tokens = word_tokenize(txt)
        seq = [word2idx.get(w, 1) for w in tokens]  # 1 = OOV

        # Pad/truncate
        if len(seq) < max_len:
            seq = seq + [0] * (max_len - len(seq))
        else:
            seq = seq[:max_len]

        sequences.append(seq)

    return np.array(sequences, dtype=np.int64)


# Creating Dataloaders

def create_dataloaders(data_dir, seq_len=100, batch_size=32):
    print(f"[INFO] Loading IMDb data (seq_len={seq_len})...")

    train_texts, train_labels = load_imdb_split(data_dir, "train")
    test_texts, test_labels = load_imdb_split(data_dir, "test")

    vocab = build_vocab(train_texts, vocab_size=10000)

    x_train = texts_to_sequences(train_texts, vocab, max_len=seq_len)
    x_test = texts_to_sequences(test_texts, vocab, max_len=seq_len)

    y_train = np.array(train_labels)
    y_test = np.array(test_labels)

    train_ds = IMDbDataset(x_train, y_train)
    test_ds = IMDbDataset(x_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    vocab_size = len(vocab)

    print(f"[INFO] Dataloaders ready — vocab size = {vocab_size}")

    return train_loader, test_loader, vocab_size, vocab
