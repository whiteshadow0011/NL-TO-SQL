from datasets import load_dataset

data = load_dataset(
    "SuperMax991/spider-text2sql"
)

train_data = data["train"]
test_data = data["test"]

def audit_split(name, split):
    print(f"\n {'='*15}{name}{'='*15}")

    print("Total examples:", len(split))


    for column in ["db_id", "question", "query", "db_schema"]:
        missing = sum(
            1 for value in split[column]
            if value is None or not str(value).strip()
        )
        print(f"Missing {column}: {missing}")

    pairs = [
        (row["db_id"], row["question"], row["query"])
        for row in split
    ]

    print("Duplicate examples:", len(pairs) - len(set(pairs)))

    print(
        "Average question length:",
        sum(len(q) for q in split["question"]) / len(split)
    )

    print(
        "Average SQL length:",
        sum(len(q) for q in split["query"]) / len(split)
    )

audit_split("TRAIN", train_data)
audit_split("TEST", test_data)

print("\nFirst TEST example:")
print(test_data[0])