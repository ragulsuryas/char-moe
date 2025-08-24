import torch
import os

with open("../tiny-shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

torch.save(train_data, "train.pt")
torch.save(val_data, "val.pt")
torch.save({'stoi': stoi, 'itos': itos, 'vocab_size': vocab_size}, "vocab.pt")

print(f"Vocab size: {vocab_size}")
print(f"Train tokens: {len(train_data)}, Val tokens: {len(val_data)}")