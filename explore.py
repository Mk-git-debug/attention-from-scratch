import torch

torch.manual_seed(0)
T, d = 4, 8                      # 4 tokens, each an 8-dimensional vector
x = torch.randn(T, d)            # stand-in for 4 word embeddings

Wq = torch.randn(d, d)
Wk = torch.randn(d, d)
Wv = torch.randn(d, d)

Q = x @ Wq
K = x @ Wk
V = x @ Wv

scores = scores = (Q @ K.T) / (d ** 0.5)          

mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(mask, float("-inf"))

weights = torch.softmax(scores, dim=-1)
out =  weights @ V                

print("mask (True = blocked):\n", mask)
print("weights:\n", weights.round(decimals=3))
print("row sums:", weights.sum(dim=-1))
print("out shape:", out.shape)