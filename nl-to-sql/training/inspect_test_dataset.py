from datasets import load_from_disk

dataset = load_from_disk("data/processed_dataset")

test_data = dataset["test"]

print("Test examples:", len(test_data))
print("Features:", test_data.column_names)

sample = test_data[0]

print("\nInput tokens:", len(sample["input_ids"]))
print("Label tokens:", len([x for x in sample["labels"] if x != -100]))

print("\nSample input IDs:")
print(sample["input_ids"][:20])

print("\nSample labels:")
print(sample["labels"][:20])