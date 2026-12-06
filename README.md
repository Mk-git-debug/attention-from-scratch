
# Attention from Scratch, Visualised

## Project Overview

This project implements multi-head causal self-attention
from scratch using PyTorch and compares the implementation
against PyTorch's built-in MultiheadAttention.

It also visualizes attention patterns from a pretrained
DistilGPT-2 model.

## Project Structure

- explore.py: Single-head attention experiment.
- attention.py: Multi-head causal self-attention implementation.
- check.py: Verification against PyTorch.
- visualize.py: Visualization of pretrained GPT-2 attention.
- plots/: Saved attention visualizations.

## Architecture

The implementation follows these steps:

1. Input embeddings
2. Query, Key and Value projections
3. Splitting into multiple attention heads
4. Attention score calculation
5. Scaling
6. Causal masking
7. Softmax
8. Weighted sum of values
9. Concatenation of heads
10. Output projection

## Verification

The custom implementation was compared with
PyTorch's MultiheadAttention using identical parameters.

Maximum difference: approximately 5.96e-08.

The outputs were equivalent within a tolerance of 1e-5.

## Visualization

A pretrained DistilGPT-2 model was used to extract
attention weights and visualize the attention pattern.

The visualization demonstrates causal attention:
each token can attend to itself and previous tokens,
but not future tokens.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Matplotlib
