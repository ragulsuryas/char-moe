from dataclasses import dataclass

@dataclass
class MoEConfig:
    vocab_size: int = 65
    embed_size: int = 384
    num_heads: int = 4
    num_layers: int = 4
    block_size: int = 256
    num_experts: int = 4
    k: int = 2
    batch_size: int = 32
    learning_rate: float = 3e-4
    max_iters: int = 1000
    device: str = "cuda"
    dropout: float = 0.2
