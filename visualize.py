
import torch
import matplotlib.pyplot as plt
import os

from transformers import AutoTokenizer, AutoModelForCausalLM


# STEP 1: Choose our pretrained model
model_name = "distilbert/distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    attn_implementation="eager"
)


# STEP 2: Choose a sentence
sentence = "The cat sat on the mat because it was tired."


# STEP 3: Convert sentence into token IDs
inputs = tokenizer(sentence, return_tensors="pt")

print("Token IDs:", inputs["input_ids"])
print("Tokens:", tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))


# STEP 4: Run the model and request attention weights
model.eval()

with torch.no_grad():
    outputs = model(
        **inputs,
        output_attentions=True,
        use_cache=False
    )


# STEP 5: Extract attention weights
attentions = outputs.attentions

print("Number of layers:", len(attentions))
print("Attention tensor shape:", attentions[0].shape)


# STEP 6: Select a layer and an attention head
layer_number = 0
head_number = 0

attention = attentions[layer_number][0, head_number]

print("Selected attention shape:", attention.shape)


# STEP 7: Prepare token labels
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

tokens = [
    token.replace("Ġ", " ").replace("Ċ", "\\n")
    for token in tokens
]


# STEP 8: Plot attention
plt.figure(figsize=(10, 8))

plt.imshow(
    attention.numpy(),
    cmap="viridis",
    aspect="auto"
)

plt.xticks(range(len(tokens)), tokens, rotation=45, ha="right")
plt.yticks(range(len(tokens)), tokens)

plt.xlabel("Key tokens (tokens being attended to)")
plt.ylabel("Query tokens (tokens doing the attending)")

plt.title(
    f"DistilGPT-2 Attention - Layer {layer_number}, Head {head_number}"
)

plt.colorbar(label="Attention weight")

plt.tight_layout()
os.makedirs("plots", exist_ok=True)
plt.savefig("plots/distilgpt2_attention.png", dpi=200)

plt.show()
