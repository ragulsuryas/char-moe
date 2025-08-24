import argparse
import torch
from moe import LanguageModel
from config import MoEConfig


def load_vocab(vocab_path):
    vocab = torch.load(vocab_path)
    return vocab["stoi"], vocab["itos"]

def load_model(cfg, model_path, device, vocab_size):
    model = LanguageModel(
        embed_size=cfg.embed_size,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        vocab_size=vocab_size,
        block_size=cfg.block_size,
        num_experts=cfg.num_experts,
        k=cfg.k,
        dropout=cfg.dropout
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    return model

def stream_text(model, stoi, itos, device, start_token=" ", max_tokens=200):
    """Yield one character at a time instead of returning the whole string."""
    x = torch.tensor([[stoi.get(start_token, 0)]], dtype=torch.long).to(device)

    with torch.no_grad():
        for new_token in model.generate(x, max_new_tokens=max_tokens):
            token_id = new_token[0, -1].item()
            yield itos[token_id]
            x = torch.cat((x, new_token[:, -1:]), dim=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream text from CharMoE")
    
    parser.add_argument("--model_path", type=str, default="models/CharMoE-0824-1933.pth")
    parser.add_argument("--vocab_path", type=str, default="data/shakespeare_char/vocab.pt")
    parser.add_argument("--max_tokens", type=int, default=500)
    parser.add_argument("--start_token", type=str, default=" ")

    args = parser.parse_args()

    cfg = MoEConfig()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    stoi, itos = load_vocab(args.vocab_path)
    model = load_model(cfg, args.model_path, device, len(stoi))

    for ch in stream_text(model, stoi, itos, device, start_token=args.start_token, max_tokens=args.max_tokens,):
        print(ch, end="", flush=True)
