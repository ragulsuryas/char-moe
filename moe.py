import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads=4, block_size=128, causal=False, dropout=0.2):
        super(MultiHeadAttention, self).__init__()
        '''
        embed_size: embedding size
        num_heads: number of heads
        '''
        assert embed_size % num_heads == 0, "embed_size must be divisible by num_heads"
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        self.causal = causal
        self.block_size = block_size

        self.W_q = nn.Linear(embed_size, embed_size)
        self.W_k = nn.Linear(embed_size, embed_size)
        self.W_v = nn.Linear(embed_size, embed_size)

        self.W_o = nn.Linear(embed_size, embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        '''
        x: input of shape (batch_size, seq_len, embed_size)
        '''
        B, T, C = x.shape

        Q = self.W_q(x) # (B, T, C)
        K = self.W_k(x) # (B, T, C)
        V = self.W_v(x) # (B, T, C)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, H, T, Dh)

        attn = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, H, T, T)
        if self.causal:
            mask = torch.tril(torch.ones(T, T, device=x.device)).unsqueeze(0).unsqueeze(0)
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        out = attn @ V  # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.W_o(out)  # (B, T, C)
        out = self.dropout(out)
        return out

class Expert(nn.Module):
    def __init__(self, embed_size, dropout=0.2):
        '''
        embed_size: embedding size
        '''
        super(Expert, self).__init__()
        self.fc1 = nn.Linear(embed_size, 4 * embed_size)
        self.fc2 = nn.Linear(4 * embed_size, embed_size)
        
    def forward(self, x):
        '''
        x: input of shape (batch_size, seq_len, embed_size)
        '''
        return self.fc2(F.relu(self.fc1(x)))

class MoE(nn.Module):
    def __init__(self, embed_size, num_experts, k, dropout=0.2):
        '''
        embed_size: embedding size
        num_experts: number of experts
        k: number of top experts to route each token to (e.g., top-1 or top-2)
        '''
        super(MoE, self).__init__()
        self.num_experts = num_experts
        self.k = k

        self.experts = nn.ModuleList([Expert(embed_size, dropout) for _ in range(num_experts)])
        self.gate = nn.Linear(embed_size, num_experts)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        '''
        x: input of shape (batch_size, seq_len, embed_size)
        '''
        B, T, C = x.shape  # (B, T, C)

        gate_scores = self.gate(x)  # (B, T, num_experts)
        topk_scores, topk_indices = torch.topk(gate_scores, k=self.k, dim=-1)  # (B, T, k)
        topk_scores = F.softmax(topk_scores, dim=-1)  # (B, T, k)

        # Compute all expert outputs in parallel
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=0)  # (num_experts, B, T, C)

        # Create a mask to select only the top-k experts per token
        mask = torch.zeros(self.num_experts, B, T, 1, device=x.device)  # (num_experts, B, T, 1)
        for i in range(self.k):
            idx = topk_indices[:, :, i]  # (B, T)
            scores = topk_scores[:, :, i]  # (B, T)
            mask[idx, torch.arange(B).unsqueeze(1), torch.arange(T).unsqueeze(0), 0] = scores

        # Apply the mask to select only the top-k experts per token
        expert_outputs = expert_outputs * mask

        # Sum the outputs of the top-k experts per token
        output = expert_outputs.sum(dim=0)  # (B, T, C)

        return output, topk_indices, topk_scores

class Block(nn.Module):
    def __init__(self, embed_size, num_heads, block_size, num_experts, k, dropout=0.2):
        '''
        embed_size: embedding size
        num_heads: number of heads
        block_size: block size
        '''
        super(Block, self).__init__()
        self.attention = MultiHeadAttention(embed_size, num_heads, block_size, causal=True, dropout=dropout)
        self.feed_forward = MoE(embed_size, num_experts, k, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
    
    def forward(self, x):
        '''
        x: input of shape (batch_size, seq_len, embed_size)
        '''
        attn_out = self.attention(self.norm1(x))
        x = x + attn_out
        ff_out, topk_indices, topk_scores = self.feed_forward(self.norm2(x))
        x = x + ff_out
        return x, topk_indices, topk_scores

class LanguageModel(nn.Module):
    def __init__(self, embed_size, num_heads, num_layers, vocab_size, block_size, num_experts, k, dropout=0.2):
        super(LanguageModel, self).__init__()
        '''
        embed_size: embedding size
        num_heads: number of heads
        num_layers: number of layers
        vocab_size: vocabulary size
        block_size: block size
        num_experts: number of experts
        k: number of top experts to route each token to (e.g., top-1 or top-2)
        '''
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_size)
        self.positional_embedding = nn.Embedding(block_size, embed_size)
        self.blocks = nn.ModuleList([Block(embed_size, num_heads, block_size, num_experts, k, dropout=dropout) for _ in range(num_layers)])
        self.ln = nn.LayerNorm(embed_size)
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x, targets=None):
        '''
        x: input of shape (batch_size, seq_len)
        targets: target of shape (batch_size, seq_len)
        '''
        B, T = x.shape
        x = self.token_embedding(x) + self.positional_embedding(torch.arange(T, device=x.device))
        topk_indices_all = []
        topk_scores_all = []
        x = self.ln(x)
        for block in self.blocks:
            x, topk_indices, topk_scores = block(x)
            topk_indices_all.append(topk_indices)
            topk_scores_all.append(topk_scores)
        x = self.fc(x)

        if targets is None:
            loss = None
        else:
            loss = F.cross_entropy(x.view(B * T, -1), targets.view(B * T))

        return x, loss, topk_indices_all, topk_scores_all

    def generate(self, x, max_new_tokens):
        '''
        x: input of shape (batch_size, seq_len)
        max_new_tokens: maximum number of new tokens to generate
        '''
        for _ in range(max_new_tokens):
            # crop last token
            idx_cond = x[:, -self.block_size:]
            # forward pass
            logits, _, _, _ = self.forward(idx_cond)
            # get the last token
            logits = logits[:, -1, :] # (B, C)
            # softmax
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from distribution
            idx_new = torch.multinomial(probs, num_samples=1)
            # append the new token to x
            x = torch.cat((x, idx_new), dim=1)
            yield idx_new
