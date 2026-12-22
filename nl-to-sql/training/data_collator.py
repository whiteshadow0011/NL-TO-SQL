import torch
from transformers import AutoTokenizer
from datasets import load_from_disk

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class SQLDataCollator:
    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        
        lables = [feature["labels"] for feature in features]

        model_input = [
            {
                "input_ids": feature["input_ids"],
                "attention_mask": feature["attention_mask"]
            } for feature in features
        ]

        batch = self.tokenizer.pad(
            model_input,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt"
        )

        max_length = batch["input_ids"].shape[1]

        padded_labels= []

        for label in lables:
            padding_length = max_length - len(label)

            if self.tokenizer.padding_side == "right":
                padded_label = label + [-100] * padding_length
            else:
                padded_label = [-100] * padding_length + label

            padded_labels.append(padded_label)

        batch["labels"] = torch.tensor(
            padded_labels,
            dtype=torch.long
        )

        return batch

if __name__ == "__main__":
    processed_dataset = load_from_disk(
        "data/processed_dataset"
    )

    train_dataset = processed_dataset["train"]

    collator = SQLDataCollator(tokenizer)

    features=[
        train_dataset[i]
        for i in range(4)
    ]

    batch = collator(features)

    print("\nBatch keys:")
    print(batch.keys())

    print("\nBatch shapes:")
    print("Input IDs:", batch["input_ids"].shape)
    print("Attention mask:", batch["attention_mask"].shape)
    print("Labels:", batch["labels"].shape)

    print("\nPadding verification:")
    print("Pad token ID:", tokenizer.pad_token_id)
    print("Input padding count:",
          (batch["input_ids"] == tokenizer.pad_token_id).sum().item())

    print("Masked label count:",
          (batch["labels"] == -100).sum().item())

    print("\nData collator test completed!")