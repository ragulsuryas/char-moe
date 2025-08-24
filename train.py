import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import mlflow
import datetime
from datasets import ShakespeareDataset
from config import MoEConfig
from moe import LanguageModel

import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

def log_routing_info(step, topk_indices_batch, x_tokens, itos, img_dir="img"):
    os.makedirs(img_dir, exist_ok=True)
    B, T, K = topk_indices_batch.shape
    num_experts = topk_indices_batch.max().item() + 1
    vocab_size = max(x_tokens.max().item() + 1, len(itos))

    routing_counts = torch.zeros(vocab_size, num_experts)
    for b in range(B):
        for t in range(T):
            token_id = x_tokens[b, t].item()
            for k_idx in range(K):
                expert_id = topk_indices_batch[b, t, k_idx].item()
                routing_counts[token_id, expert_id] += 1

    routing_counts = routing_counts.numpy()
    char_labels = [itos[i] if i in itos else f"<{i}>" for i in range(vocab_size)]

    fig_w = max(12, num_experts * 1.2)
    fig_h = max(8, vocab_size * 0.4)
    plt.figure(figsize=(fig_w, fig_h))
    sns.heatmap(
        routing_counts,
        cmap="viridis",
        annot=True, fmt=".0f",
        cbar=True,
        xticklabels=[f"E{i}" for i in range(num_experts)],
        yticklabels=char_labels,
        linewidths=0.5, linecolor="gray",
        annot_kws={"size": 8, "color": "black"}
    )
    plt.xlabel("Experts", fontsize=14)
    plt.ylabel("Characters", fontsize=14)
    plt.title(f"Token-to-Expert Routing (step {step})", fontsize=16, weight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=12)
    plt.yticks(fontsize=10)
    plt.tight_layout()

    img_path = os.path.join(img_dir, f"routing_step_{step}.png")
    plt.savefig(img_path, dpi=300, bbox_inches="tight")
    plt.close()
    return img_path

def calculate_accuracy(logits, targets):
    return (logits.argmax(dim=-1) == targets).float().mean()

def train_steps(model, loader, optimizer, device, max_iters, itos, writer, interval=200):
    model.train()
    total_loss, total_acc = 0, 0
    step = 0
    progress = tqdm(total=max_iters, desc="Training")

    while step < max_iters:
        for x, y in loader:
            if step >= max_iters:
                break
            x, y = x.to(device), y.to(device)
            logits, loss, topk_indices_all, _ = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            acc = calculate_accuracy(logits, y)
            total_loss += loss.item()
            total_acc += acc.item()
            step += 1

            avg_loss = total_loss / step
            avg_acc = total_acc / step
            progress.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.4f}"})
            progress.update(1)

            writer.add_scalar("train/loss", loss.item(), step)
            writer.add_scalar("train/acc", acc.item(), step)

            if step % interval == 0:
                last_layer_topk = topk_indices_all[-1]
                img_path = log_routing_info(step, last_layer_topk, x, itos, img_dir="img")
                mlflow.log_artifact(img_path)

    progress.close()
    return total_loss / step, total_acc / step

def validate(model, loader, device, writer, step):
    model.eval()
    total_loss, total_acc = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, loss, _, _ = model(x, y)
            total_loss += loss.item()
            total_acc += calculate_accuracy(logits, y).item()

    avg_loss = total_loss / len(loader)
    avg_acc = total_acc / len(loader)

    writer.add_scalar("val/loss", avg_loss, step)
    writer.add_scalar("val/acc", avg_acc, step)
    return avg_loss, avg_acc

def main():

    cfg = MoEConfig()
    train_data = torch.load("data/shakespeare_char/train.pt")
    val_data = torch.load("data/shakespeare_char/val.pt")
    vocab = torch.load("data/shakespeare_char/vocab.pt")

    train_loader = DataLoader(ShakespeareDataset(train_data, cfg.block_size),
                              batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(ShakespeareDataset(val_data, cfg.block_size),
                            batch_size=cfg.batch_size)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = LanguageModel(
        embed_size=cfg.embed_size,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        block_size=cfg.block_size,
        vocab_size=cfg.vocab_size,
        num_experts=cfg.num_experts,
        k=cfg.k,
        dropout=cfg.dropout).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    version = datetime.datetime.now().strftime("%m%d-%H%M")
    writer = SummaryWriter(f"runs/CharMoE-{version}")
    mlflow.set_experiment("experiment")

    with mlflow.start_run(run_name=f"CharMoE-{version}"):
        mlflow.log_params(vars(cfg))

        train_loss, train_acc = train_steps(model, train_loader, optimizer, device, cfg.max_iters, vocab["itos"], writer)

        val_loss, val_acc = validate(model, val_loader, device, writer, cfg.max_iters)
        print(f"Training complete | Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

        mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})

        model_file = f"models/CharMoE-{version}.pth"
        torch.save(model.state_dict(), model_file)
        mlflow.log_artifact(model_file)

    writer.close()

if __name__ == "__main__":
    main()
