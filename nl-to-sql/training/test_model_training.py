import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

print("loading tokenizers...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading Model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16,)

if torch.cuda.is_available():
    model = model.to("cuda")
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    print("CUDA not available. Using CPU.")
    model = model.to("cpu")

print("\nModel loaded successfully!")
print("Model device:", next(model.parameters()).device)
print("Model dtype:", next(model.parameters()).dtype)

prompt = "Show all employees earning more than 50000"

messages = [
    {
        "role": "user",
        "content": prompt,
    }
]


inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
)


if isinstance(inputs, torch.Tensor):
    input_ids = inputs
else:
    input_ids = inputs["input_ids"]

input_ids = input_ids.to(next(model.parameters()).device)

with torch.no_grad():
    outputs = model(input_ids=input_ids)

print("\nForward pass successful!")
print("Output shape:", outputs.logits.shape)
