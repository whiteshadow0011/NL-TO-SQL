import torch
import sqlite3
import re
import time
import csv
import random

from pathlib import Path
from collections import Counter

from datasets import load_from_disk, load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

ADAPTER_DIR = "outputs/nl_to_sql_lora_2epochs"

DATASET_PATH = "data/processed_dataset"

PROJECT_DIR = Path(".")

DATABASE_ROOTS = [
    PROJECT_DIR / "data/spider/database",
    PROJECT_DIR / "data/spider/test_database"
]

MAX_EXAMPLES = 1659
MAX_NEW_TOKENS = 256
RANDOM_SEED = 42


# ==========================================
# 2. DEVICE AND MODEL LOADING
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dtype = torch.float16 if device == "cuda" else torch.float32

print("Using device:", device)

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("\nLoading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=model_dtype
)

base_model.to(device)

print("\nLoading 2-epoch LoRA adapter...")
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR
)

model.eval()

print("Model loaded successfully!")


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

print("\nLoading processed test dataset...")
dataset = load_from_disk(DATASET_PATH)
test_data = dataset["test"]

print("Loading original dataset for database IDs...")
original_dataset = load_dataset("SuperMax991/spider-text2sql")
original_test = original_dataset["test"]

if len(test_data) != len(original_test):
    raise ValueError("Processed and original test sizes do not match!")

print("Total test examples:", len(test_data))


# ==========================================
# 4. SQL HELPER FUNCTIONS
# ==========================================

def normalize_sql(sql):
    sql = sql.lower().strip()
    sql = re.sub(r"\s+", " ", sql)
    sql = re.sub(r"\s*([(),;=<>])\s*", r"\1", sql)
    return sql.rstrip(";")


def clean_generated_sql(sql):
    sql = sql.strip()

    sql = re.sub(
        r"```(?:sql)?",
        "",
        sql,
        flags=re.IGNORECASE
    )

    sql = sql.replace("```", "").strip()

    match = re.search(
        r"\b(SELECT|WITH)\b",
        sql,
        flags=re.IGNORECASE
    )

    if match:
        sql = sql[match.start():]

    return sql.strip()


def find_database(db_id):
    for root in DATABASE_ROOTS:
        db_path = root / db_id / f"{db_id}.sqlite"

        if db_path.exists():
            return db_path

    return None


# ==========================================
# 5. SQL EXECUTION
# ==========================================

def execute_sql(sql, db_path):

    sql = clean_generated_sql(sql)

    if not re.match(r"^\s*(SELECT|WITH)\b", sql, re.IGNORECASE):
        return False, None, "Invalid or unsupported SQL statement"

    try:
        database_uri = db_path.resolve().as_uri() + "?mode=ro"

        connection = sqlite3.connect(
            database_uri,
            uri=True,
            timeout=10
        )

        try:
            cursor = connection.cursor()
            cursor.execute(sql)
            rows = cursor.fetchall()

            return True, rows, ""

        finally:
            connection.close()

    except Exception as error:
        return False, None, str(error)


# ==========================================
# 6. EXECUTION RESULT COMPARISON
# ==========================================

def normalize_value(value):

    if isinstance(value, float):
        return round(value, 6)

    if isinstance(value, bytes):
        return value.hex()

    return value


def normalize_rows(rows):

    return [
        tuple(normalize_value(value) for value in row)
        for row in rows
    ]


def compare_execution_results(
    expected_rows,
    predicted_rows,
    expected_sql
):

    expected_rows = normalize_rows(expected_rows)
    predicted_rows = normalize_rows(predicted_rows)

    has_order_by = bool(
        re.search(r"\bORDER\s+BY\b", expected_sql, re.IGNORECASE)
    )

    if has_order_by:
        return expected_rows == predicted_rows

    return Counter(expected_rows) == Counter(predicted_rows)


# ==========================================
# 7. EVALUATION COUNTERS
# ==========================================

finetuned_exact_correct = 0
finetuned_execution_correct = 0

gold_execution_failures = 0
finetuned_execution_failures = 0

finetuned_time = 0

results = []


# ==========================================
# 8. SELECT TEST EXAMPLES
# ==========================================

random.seed(RANDOM_SEED)

sample_indices = random.sample(
    range(len(test_data)),
    min(MAX_EXAMPLES, len(test_data))
)

actual_examples = len(sample_indices)

print("\n" + "=" * 65)
print("STARTING 2-EPOCH FINE-TUNED MODEL EVALUATION")
print("=" * 65)

print("Examples:", actual_examples)
print("Metrics: Exact Match + Execution Accuracy")


# ==========================================
# 9. MAIN EVALUATION LOOP
# ==========================================

for count, index in enumerate(sample_indices, start=1):

    sample = test_data[index]

    db_id = original_test[index]["db_id"]

    db_path = find_database(db_id)

    if db_path is None:
        raise FileNotFoundError(
            f"SQLite database not found for {db_id}"
        )

    input_ids = sample["input_ids"]
    labels = sample["labels"]

    answer_start = next(
        j for j, token in enumerate(labels)
        if token != -100
    )

    prompt_ids = input_ids[:answer_start]

    expected_ids = [
        token for token in labels
        if token != -100
    ]

    input_tensor = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.ones_like(input_tensor)

    expected_sql = tokenizer.decode(
        expected_ids,
        skip_special_tokens=True
    ).strip()


    # --------------------------------------
    # A. FINE-TUNED MODEL GENERATION
    # --------------------------------------

    start_time = time.time()

    with torch.inference_mode():

        finetuned_output = model.generate(
            input_ids=input_tensor,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    if device == "cuda":
        torch.cuda.synchronize()

    generation_time = time.time() - start_time
    finetuned_time += generation_time

    finetuned_sql = tokenizer.decode(
        finetuned_output[0][len(prompt_ids):],
        skip_special_tokens=True
    ).strip()

    finetuned_sql = clean_generated_sql(finetuned_sql)


    # --------------------------------------
    # B. EXACT MATCH ACCURACY
    # --------------------------------------

    finetuned_exact_match = (
        normalize_sql(finetuned_sql)
        == normalize_sql(expected_sql)
    )

    if finetuned_exact_match:
        finetuned_exact_correct += 1


    # --------------------------------------
    # C. EXECUTE EXPECTED SQL
    # --------------------------------------

    gold_ok, expected_rows, gold_error = execute_sql(
        expected_sql,
        db_path
    )

    finetuned_execution_match = False
    finetuned_execution_ok = False
    finetuned_error = ""

    if gold_ok:

        finetuned_execution_ok, finetuned_rows, finetuned_error = execute_sql(
            finetuned_sql,
            db_path
        )

        if finetuned_execution_ok:

            finetuned_execution_match = compare_execution_results(
                expected_rows,
                finetuned_rows,
                expected_sql
            )

            if finetuned_execution_match:
                finetuned_execution_correct += 1

        else:
            finetuned_execution_failures += 1

    else:
        gold_execution_failures += 1


    # --------------------------------------
    # D. SAVE RESULTS
    # --------------------------------------

    results.append({

        "test_index": index,
        "db_id": db_id,

        "expected_sql": expected_sql,
        "finetuned_sql": finetuned_sql,

        "finetuned_exact_match": finetuned_exact_match,

        "gold_execution_ok": gold_ok,
        "finetuned_execution_ok": finetuned_execution_ok,

        "finetuned_execution_match": finetuned_execution_match,

        "finetuned_execution_error": finetuned_error,
        "gold_execution_error": gold_error,

        "finetuned_time": round(generation_time, 4)

    })


    # --------------------------------------
    # E. PRINT PROGRESS
    # --------------------------------------

    print("\n" + "=" * 75)
    print(f"TEST EXAMPLE {count}/{actual_examples}")
    print("Dataset index:", index)
    print("Database ID:", db_id)

    print("\nEXPECTED SQL:")
    print(expected_sql)

    print("\nFINE-TUNED SQL:")
    print(finetuned_sql)

    print("\nEXACT MATCH:")
    print("Fine-tuned:", finetuned_exact_match)

    print("\nEXECUTION:")
    print("Expected SQL executed:", gold_ok)
    print("Fine-tuned SQL executed:", finetuned_execution_ok)

    if gold_ok:
        print("Fine-tuned execution match:", finetuned_execution_match)
    else:
        print("Gold SQL execution error:", gold_error)


# ==========================================
# 10. FINAL ACCURACY
# ==========================================


finetuned_exact_accuracy = (
    finetuned_exact_correct / actual_examples
) * 100

valid_gold_examples = actual_examples - gold_execution_failures

if valid_gold_examples > 0:

    finetuned_execution_accuracy = (
        finetuned_execution_correct / valid_gold_examples
    ) * 100

else:
    finetuned_execution_accuracy = 0


finetuned_avg_time = finetuned_time / actual_examples


# ==========================================
# 11. PRINT FINAL REPORT
# ==========================================

print("\n" + "=" * 70)
print("2-EPOCH FINE-TUNED MODEL EVALUATION")
print("=" * 70)

print("Total test examples:", actual_examples)
print("Valid gold SQL executions:", valid_gold_examples)
print("Gold SQL execution failures:", gold_execution_failures)

print("\nFINE-TUNED MODEL")
print("-" * 40)

print("Exact matches:", finetuned_exact_correct)
print(f"Exact match accuracy: {finetuned_exact_accuracy:.2f}%")

print("Execution matches:", finetuned_execution_correct)
print(f"Execution accuracy: {finetuned_execution_accuracy:.2f}%")

print("SQL execution failures:", finetuned_execution_failures)
print(f"Average generation time: {finetuned_avg_time:.3f} seconds")

print("\nTOTAL GENERATION TIME")
print("-" * 40)

print(f"Fine-tuned model: {finetuned_time:.2f} seconds")


# ==========================================
# 12. SAVE CSV RESULTS
# ==========================================

output_file = "2epoch_finetuned_evaluation_results.csv"

with open(
    output_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


print("\nResults saved to:", output_file)
print("\nEvaluation completed!")
