from datasets import load_dataset
from transformers import AutoTokenizer

dataset = load_dataset("SuperMax991/spider-text2sql")

model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)

example = dataset["train"][0]

question = example["question"]
schema = example["db_schema"]
sql = example["query"]

message = [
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
    },
    {
        "role": "assistant",
        "content": sql
    }
]

formatted_text = tokenizer.apply_chat_template(
    message,
    tokenize=False,
    add_generation_prompt=False,
)

print(formatted_text)


tokenized = tokenizer(
    formatted_text,
    return_tensors="pt"
)

print("\n========== TOKENIZED OUTPUT ==========")
print(tokenized)

decoded = tokenizer.decode(
    tokenized["input_ids"][0],
    skip_special_tokens=False
)

print("\n========== DECODED TEXT ==========")
print(decoded)