
import torch
import torch.nn as nn

from attention import MultiHeadAttention

torch.manual_seed(42)

# Architecture
d_model = 12
num_heads = 3

# Create both implementations
our_model = MultiHeadAttention(d_model, num_heads)

pytorch_model = nn.MultiheadAttention(
    embed_dim=d_model,
    num_heads=num_heads,
    batch_first=True
)

# Copy our weights into PyTorch's implementation
with torch.no_grad():

    pytorch_model.in_proj_weight.copy_(
        torch.cat([
            our_model.Wq.weight,
            our_model.Wk.weight,
            our_model.Wv.weight
        ], dim=0)
    )

    pytorch_model.in_proj_bias.copy_(
        torch.cat([
            our_model.Wq.bias,
            our_model.Wk.bias,
            our_model.Wv.bias
        ], dim=0)
    )

    pytorch_model.out_proj.weight.copy_(our_model.Wo.weight)
    pytorch_model.out_proj.bias.copy_(our_model.Wo.bias)

# Create input
B, T = 3, 6
x = torch.randn(B, T, d_model)

# Causal mask for PyTorch
mask = torch.triu(
    torch.ones(T, T, dtype=torch.bool),
    diagonal=1
)

# Run our implementation
our_output = our_model(x)

# Run PyTorch implementation
pytorch_output, _ = pytorch_model(
    x, x, x,
    attn_mask=mask,
    need_weights=False
)

# Compare outputs
difference = (our_output - pytorch_output).abs().max()

print("Our output shape:", our_output.shape)
print("PyTorch output shape:", pytorch_output.shape)
print("Maximum difference:", difference.item())
print("Equivalent:", torch.allclose(
    our_output, pytorch_output, atol=1e-5
))
