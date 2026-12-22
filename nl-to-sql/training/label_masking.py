from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
import random
import numpy as np

dataset = load_dataset("SuperMax991/spider-text2sql")

original_train = dataset["train"]
test_data = dataset["test"]

db_ids = list(set(original_train["db_id"]))

random.Random(42).shuffle(db_ids)

val_data_count= max(1, round(len(db_ids) * 0.10))

val_data_ids = set(db_ids[:val_data_count])

train_indices = []
val_indices = []

for i, db_id in enumerate(original_train["db_id"]):
    if db_id in val_data_ids:
        val_indices.append(i)
    else:
        train_indices.append(i)

train_data = original_train.select(train_indices)
val_data = original_train.select(val_indices)

final_dataset = DatasetDict({
    "train" : train_data,
    "validation" : val_data,
    "test" : test_data
})

model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

def preprocessor_function(example):
    question = example["question"]
    schema = example["db_schema"]
    sql = example["query"]

    prompt_messages = [
        {
            "role": "system",
            "content": (
                "You are an expert SQL assistant. "
                "Generate correct SQL queries based on "
                "the provided database schema and question."
            )
        },
        {
            "role": "user",
            "content": (
                f"Database Schema:\n{schema}\n\n"
                f"Question:\n{question}\n\n"
                "Generate the SQL query."
            )
        }
    ]   

    full_messages = prompt_messages + [
        {
            "role" : "assistant",
            "content" : sql
        }
    ]

    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]

    full_output = tokenizer.apply_chat_template(
        full_messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True
    )

    input_ids = full_output["input_ids"]
    attention_mask = full_output["attention_mask"]

    labels = input_ids.copy()

    labels[:len(prompt_ids)] = [-100] * len(prompt_ids)

    return{
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels 
    }

processed_dataset = final_dataset.map(preprocessor_function, remove_columns=dataset["train"].column_names)


print("\nThis is processed_dataset")
print(processed_dataset)

print("\nTraining example:")
print(processed_dataset["train"][0].keys())

print("\nDataset sizes:")
print("Train:", len(processed_dataset["train"]))
print("Validation:", len(processed_dataset["validation"]))
print("Test:", len(processed_dataset["test"]))


for splits in ["train", "validation", "test"]:
    split = processed_dataset[splits]

    input_lengths = [
        len(example["input_ids"]) for example in split
    ]

    sql_lengths = [
        sum(label != -100 for label in example["labels"])
        for example in split
    ] 

    print(f"\n{splits.upper()} DATASET")

    print("\nInput token lengths:")
    print("Minimum:", min(input_lengths))
    print("Maximum:", max(input_lengths))
    print("Average:", round(np.mean(input_lengths), 2))
    print("Median:", np.median(input_lengths))
    print("90th percentile:", np.percentile(input_lengths, 90))
    print("95th percentile:", np.percentile(input_lengths, 95))
    print("99th percentile:", np.percentile(input_lengths, 99))

    print("\nSQL training token lengths:")
    print("Average:", round(np.mean(sql_lengths), 2))
    print("Maximum:", max(sql_lengths))



train_split = processed_dataset["train"]

lengths = [
    len(example["input_ids"]) for example in train_split
]

longest_indices = sorted(
    range(len(lengths)),
    key=lambda i:lengths[i],
    reverse=True
)[:5]

for i in longest_indices:
    original = final_dataset["train"][i]
    processed = train_split[i]

    sql_tokens= sum(
        labels != -100
        for labels in processed["labels"]
    )

    prompt_tokens = len(processed["input_ids"]) - sql_tokens

    print("\n------------------------------")
    print("Database:", original["db_id"])
    print("Question:", original["question"])
    print("Total tokens:", len(processed["input_ids"]))
    print("Prompt tokens:", prompt_tokens)
    print("SQL tokens:", sql_tokens)
    print("Schema characters:", len(original["db_schema"]))
    print("Schema preview:", original["db_schema"][:300])


processed_dataset.save_to_disk(
    "data/processed_dataset"
)

print("Processed dataset saved successfully!")