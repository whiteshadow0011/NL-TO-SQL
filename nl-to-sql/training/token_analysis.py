from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np

data = load_dataset("SuperMax991/spider-text2sql")

train_data = data["train"]

model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)

question_len = []
sql_len = []
combined_len = []

for row in train_data:
    question = row["question"]
    schema = row["db_schema"]
    sql = row["query"]

    question_token = tokenizer(question)["input_ids"]
    sql_token = tokenizer(sql)["input_ids"]

    prompt = f"""
Database Schema:
{schema}

Question:
{question}

Generate the SQL query
"""
    prompt_tokens = tokenizer(prompt)["input_ids"]

    question_len.append(len(question_token))
    sql_len.append(len(sql_token))
    combined_len.append(len(prompt_tokens) + len(sql_token))

def show_statistics(name, lengths):
    print(f"\n{"="*15}{name}{"="*15}")

    print("Minimum:", min(lengths))
    print("Maximum:", max(lengths))
    print("Average:", round(np.mean(lengths), 2))
    print("Median:", np.median(lengths))

    for percentile in [90, 95, 99]:
        print(
            f"{percentile}th percentile:",
            round(np.percentile(lengths, percentile), 2)
        )

show_statistics("QUESTION TOKENS", question_len)
show_statistics("SQL TOKENS", sql_len)
show_statistics("COMBINED TOKENS", combined_len)