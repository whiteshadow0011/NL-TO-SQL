import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import load_from_disk

from data_collator import SQLDataCollator

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

processed_dataset = load_from_disk("data/processed_dataset")
train_dataset = processed_dataset["train"]

collator = SQLDataCollator(tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collator,
)

batch = next(iter(train_loader))

print("Batch keys:", list(batch.keys()))

print("\nBatch shapes:")
print("Input IDs:", batch["input_ids"].shape)
print("Attention mask:", batch["attention_mask"].shape)
print("Labels:", batch["labels"].shape)

assert batch["input_ids"].shape == batch["attention_mask"].shape
assert batch["input_ids"].shape == batch["labels"].shape

padding_positions = batch["attention_mask"] == 0

assert torch.all(batch["labels"][padding_positions] == -100)

valid_labels = (batch["labels"] != -100).sum().item()

print("\nPadding positions:", padding_positions.sum().item())
print("Valid training label tokens:", valid_labels)

print("\nDataLoader test passed!")