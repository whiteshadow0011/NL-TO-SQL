from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer
import re

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nLoading processed dataset...")
processed = load_from_disk("data/processed_dataset")
processed_test = processed["test"]

print("\nLoading original dataset...")
original = load_dataset("SuperMax991/spider-text2sql")
original_test = original["test"]

def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

question_matches = 0
query_matches = 0
mismatches = []

print("\nVerifying test example alignment...")

for i in range(len(processed_test)):
    sample = processed_test[i]

    input_ids = sample["input_ids"]
    labels = sample["labels"]

    answer_start = next(
        j for j, token in enumerate(labels)
        if token != -100
    )

    prompt_text = tokenizer.decode(
        input_ids[:answer_start],
        skip_special_tokens=True
    )

    expected_ids = [
        token for token in labels
        if token != -100
    ]

    expected_sql = tokenizer.decode(
        expected_ids,
        skip_special_tokens=True
    )

    original_question = original_test[i]["question"]
    original_query = original_test[i]["query"]

    question_ok = (
        normalize(original_question) in normalize(prompt_text)
    )

    query_ok = (
        normalize(expected_sql) == normalize(original_query)
    )

    question_matches += question_ok
    query_matches += query_ok

    if not question_ok or not query_ok:
        mismatches.append(i)

print("\n" + "=" * 50)
print("DATASET ALIGNMENT RESULTS")
print("=" * 50)

print("Total examples:", len(processed_test))
print("Question matches:", question_matches)
print("SQL matches:", query_matches)
print("Mismatched examples:", len(mismatches))

if not mismatches:
    print("\nSUCCESS: Test dataset alignment verified!")
else:
    print("\nFirst mismatched indices:", mismatches[:10])
