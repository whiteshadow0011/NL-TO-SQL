from datasets import load_dataset

data = load_dataset(
    "SuperMax991/spider-text2sql"
)

print(data)

print("\nAvailable splits:")
print(data.keys())

print("\nFirst training example:")
print(data["train"][0])