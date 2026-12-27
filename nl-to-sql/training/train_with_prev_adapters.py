import os
import sys
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM
from datasets import load_from_disk
from peft import PeftModel


# ============================================================
# FIND DATA COLLATOR
# ============================================================

print("Locating data_collator.py...")

collator_file = None

for search_dir in ["/kaggle/input", "/kaggle/working"]:
    for root, dirs, files in os.walk(search_dir):
        if "data_collator.py" in files:
            collator_file = os.path.join(root, "data_collator.py")
            break
    if collator_file:
        break

if collator_file is None:
    raise FileNotFoundError("data_collator.py not found!")

TRAINING_DIR = os.path.dirname(collator_file)
sys.path.insert(0, TRAINING_DIR)

from data_collator import SQLDataCollator, tokenizer

print("Collator found:", collator_file)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

# Existing processed dataset in Kaggle Dataset
DATASET_PATH = "data/processed_dataset"

# edit this when you need to use the previous adapters fom previous train
ADAPTER_PATH = "outputs/nl_to_sql_lora_full_v1"

# make a new output path for storing the new adapters after training
OUTPUT_DIR = "outputs/nl_to_sql_lora_2epochs"

BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4

LEARNING_RATE = 1e-4

# One additional epoch (2 epochs total)
NUM_EPOCHS = 1

MAX_TRAINING_STEPS = None
MAX_VALIDATION_STEPS = None


# ============================================================
# VERIFY REQUIRED PATHS
# ============================================================

if not os.path.isdir(DATASET_PATH):
    raise FileNotFoundError(
        f"Processed dataset not found: {DATASET_PATH}"
    )

if not os.path.isfile(
    os.path.join(ADAPTER_PATH, "adapter_config.json")
):
    raise FileNotFoundError(
        f"Original LoRA adapter not found: {ADAPTER_PATH}\n"
        "Check that the project ZIP was extracted correctly."
    )

print("\nDataset:", DATASET_PATH)
print("Original adapter:", ADAPTER_PATH)
print("Output adapter:", OUTPUT_DIR)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nUsing device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading processed dataset...")

processed_dataset = load_from_disk(DATASET_PATH)

train_dataset = processed_dataset["train"]
val_dataset = processed_dataset["validation"]

collator = SQLDataCollator(tokenizer)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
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


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("\nLoading base model...")

model_dtype = (
    torch.float16 if device.type == "cuda"
    else torch.float32
)

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=model_dtype,
    low_cpu_mem_usage=True
)

base_model.to(device)

base_model.config.use_cache = False

base_model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)


# ============================================================
# LOAD EXISTING LORA ADAPTER
# ============================================================

print("\nLoading existing LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    is_trainable=True
)

model.print_trainable_parameters()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING AND VALIDATION
# ============================================================

best_val_loss = float("inf")

os.makedirs(OUTPUT_DIR, exist_ok=True)

for epoch in range(NUM_EPOCHS):

    print(
        f"\n========== ADDITIONAL EPOCH "
        f"{epoch + 1}/{NUM_EPOCHS} =========="
    )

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

        if (step + 1) % 100 == 0:
            print(
                f"Training step {step + 1} | "
                f"Loss: {loss.item():.4f}"
            )

    avg_train_loss = total_train_loss / max(train_steps, 1)

    print(f"\nAverage training loss: {avg_train_loss:.4f}")


    # ========================================================
    # VALIDATION
    # ========================================================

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


    # ========================================================
    # SAVE ADAPTER
    # ========================================================

    if avg_val_loss < best_val_loss:

        best_val_loss = avg_val_loss

        print("\nValidation loss improved. Saving adapter...")

        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("Adapter saved to:", OUTPUT_DIR)


print("\nAdditional training completed!")

print("Final adapter location:", OUTPUT_DIR)
print("Best validation loss:", best_val_loss)
