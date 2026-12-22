import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_from_disk

from data_collator import SQLDataCollator

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading dataset...")
dataset = load_from_disk("data/processed_dataset")
train_dataset = dataset["train"]

collator = SQLDataCollator(tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    collate_fn=collator,
)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)

batch = next(iter(train_loader))

batch = {
    key: value.to(device)
    for key, value in batch.items()
}

optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad),
    lr=2e-4,
)

model.train()

outputs = model(
    input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"],
    labels=batch["labels"]
)

loss = outputs.loss

print("\nTraining loss:", loss.item())

loss.backward()

optimizer.step()

print("Optimizer step completed!")
print("Tiny training test successful!")

