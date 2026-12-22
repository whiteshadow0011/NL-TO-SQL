import os
import torch

from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

from data_collator import SQLDataCollator, tokenizer

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
DATASET_PATH = "data/processed_dataset"
OUTPUT_DIR = "outputs/nl_to_sql_lora_full_v1"

BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 1

# Initial smoke test limits.
# Set these to None after the test succeeds.
MAX_TRAINING_STEPS = None
MAX_VALIDATION_STEPS = None

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


print("\nLoading processed dataset...")

processed_dataset = torch.load(
    DATASET_PATH,
    map_location="cpu"
) if False else None

from datasets import load_from_disk

processed_dataset = load_from_disk(DATASET_PATH)

train_dataset = processed_dataset["train"]
val_dataset = processed_dataset["validation"]

collator = SQLDataCollator(tokenizer)

train_loader = DataLoader( #this provides the given below features to apply on data so we use it    
    train_dataset,
    batch_size=BATCH_SIZE, #size of every batch
    shuffle=True, #every epoch shuffles the data
    collate_fn=collator, #padding
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collator,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

print("Training examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))


print("\nLoading model...")

model_dtype = (
    torch.float16 if device.type == "cuda"
    else torch.float32
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=model_dtype,
    low_cpu_mem_usage=True
)

model.to(device)

model.config.use_cache = False

# Reduce memory usage during training.
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)


print("\nAttaching LoRA adapters...")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ]
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()


optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad),
    lr=LEARNING_RATE
)


#Training and Validation Loop////////////////////////////////////////////////

best_val_loss = float("inf")

os.makedirs(OUTPUT_DIR, exist_ok=True)

for epoch in range(NUM_EPOCHS):

    print(f"\n========== EPOCH {epoch + 1}/{NUM_EPOCHS} ==========")

    model.train()

    total_train_loss = 0.0
    train_steps = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(train_loader):

        if MAX_TRAINING_STEPS is not None:
            if step >= MAX_TRAINING_STEPS:
                break

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"]
        )

        loss = outputs.loss

        total_train_loss += loss.item()
        train_steps += 1

        group_start = (
            step // GRADIENT_ACCUMULATION_STEPS
        ) * GRADIENT_ACCUMULATION_STEPS

        current_group_size = min(
            GRADIENT_ACCUMULATION_STEPS,
            len(train_loader) - group_start
        )

        (loss / current_group_size).backward()

        should_update = (
            (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            or step + 1 == len(train_loader)
            or (
                MAX_TRAINING_STEPS is not None
                and step + 1 == MAX_TRAINING_STEPS
            )
        )

        if should_update:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 5 == 0:
            print(
                f"Training step {step + 1} | "
                f"Loss: {loss.item():.4f}"
            )

    avg_train_loss = total_train_loss / max(train_steps, 1)

    print(f"\nAverage training loss: {avg_train_loss:.4f}")


    model.eval()

    total_val_loss = 0.0
    val_steps = 0

    with torch.no_grad():

        for step, batch in enumerate(val_loader):

            if MAX_VALIDATION_STEPS is not None:
                if step >= MAX_VALIDATION_STEPS:
                    break

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"]
            )

            total_val_loss += outputs.loss.item()
            val_steps += 1

    avg_val_loss = total_val_loss / max(val_steps, 1)

    print(f"Average validation loss: {avg_val_loss:.4f}")

    #Save best model/////////////////////////////////////////////////////

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        print("\nValidation loss improved. Saving adapter...")

        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("Adapter saved to:", OUTPUT_DIR)



print("\nTraining test completed!")