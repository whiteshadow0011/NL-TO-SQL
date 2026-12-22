from datasets import load_dataset, DatasetDict
import random

data = load_dataset("SuperMax991/spider-text2sql")

original_train = data["train"]
test_data = data["test"]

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

print("\nDataset division:")

for name, split in final_dataset.items():
    print(f"{name}: {len(split)} examples")

train_dbs = set(train_data["db_id"])
val_dbs = set(val_data["db_id"])
test_dbs = set(test_data["db_id"])

print("\nDatabase overlap:")
print("Train vs Validation:", len(train_dbs & val_dbs))
print("Train vs Test:", len(train_dbs & test_dbs))
print("Validation vs Test:", len(val_dbs & test_dbs))