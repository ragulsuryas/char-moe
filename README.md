## char-moe: Character-Level Mixture of Experts Language Model

char-moe is a character-level generative model based on a Mixture of Experts (MoE) Transformer.
Instead of using a single dense feedforward layer per block, Char-MoE activates only the top-k experts per token, improving efficiency while maintaining modeling power.

We tokenize text at the character level, where each symbol (letters, spaces, punctuation) is treated as an atomic token.
This provides a fine-grained modeling setup, particularly well-suited for compact datasets such as Shakespeare’s works.

## References

- Shazeer, N., et al. (2017). ["Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer"](https://arxiv.org/abs/1701.06538). *arXiv preprint arXiv:1701.06538.*  
- Vaswani, A., et al. (2017). ["Attention is All You Need"](https://arxiv.org/abs/1706.03762). *NeurIPS 2017.*  
- Karpathy, A. (2023). [nanoGPT](https://github.com/karpathy/nanoGPT) – Simple GPT training implementation in PyTorch.  

## License

MIT

