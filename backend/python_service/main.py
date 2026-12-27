import json
import re
import torch

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

ADAPTER_PATH = (
    r"D:\pytorch\nl-to-sql\outputs\nl_to_sql_lora_2epochs"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = None
model = None


# --------------------------------------------------
# Request Model
# --------------------------------------------------

class SQLRequest(BaseModel):
    question: str
    schema: dict

class SQLCorrectionRequest(BaseModel):
    question: str
    schema: dict
    incorrect_sql: str
    error_message: str

# --------------------------------------------------
# Load Model During Startup
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model

    print(f"Loading model on: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH
    )

    model = model.to(device)
    model.eval()

    print("Base model loaded successfully!")
    print("LoRA adapter loaded successfully!")
    print("Model is ready for inference!")

    yield

    model = None
    tokenizer = None

    print("Model resources released!")


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="NL-to-SQL Inference API",
    description="Generate SQL using a fine-tuned Qwen model",
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# Home Route
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "success": True,
        "message": "NL-to-SQL Python service is running"
    }


# --------------------------------------------------
# Health Route
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "success": True,
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device
    }


# --------------------------------------------------
# Prompt Formatter
# --------------------------------------------------


def create_prompt(question, schema):

    schema_lines = []

    for table_name, columns in schema.items():
        schema_lines.append(f"Table: {table_name}")

        for column in columns:
            details = [
                f"Column: {column['column']}",
                f"Type: {column['type']}"
            ]

            if column["primaryKey"]:
                details.append("PRIMARY KEY")

            if column["foreignKey"]:
                fk = column["foreignKey"]
                details.append(
                    f"FOREIGN KEY REFERENCES {fk['table']}({fk['column']})"
                )

            schema_lines.append("  - " + ", ".join(details))

        schema_lines.append("")

    schema_text = "\n".join(schema_lines)

    system_message = """
        You are an expert text-to-SQL assistant.
        Your task is to generate a correct SQL query using only the
        provided database schema and the user's question.

        Follow these rules strictly:

        1. Use only tables and columns explicitly present in the schema.
        2. Never invent, assume, or modify table or column names.
        3. Always use the correct table for each column.
        4. Use table aliases only when necessary, and ensure every
        qualified column belongs to the referenced table.
        5. Follow the foreign-key relationships provided in the schema
        when joining tables.
        6. Do not create unnecessary joins.
        7. Understand exactly what the question is asking before
        choosing SELECT columns, filters, joins, or aggregations.
        8. Do not add COUNT, SUM, AVG, MAX, or MIN unless the question
        requires that operation.
        9. Use single quotes for SQL string values.
        10. Return only the SQL query. Do not include explanations,
            Markdown, or code fences.
    """

    user_message = f"""
        Database Schema:

        {schema_text}

        Question:
        {question}

        Generate the SQL query using the schema and instructions above.
    """

    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    return prompt


def create_correction_prompt(question, schema, incorrect_sql, error_message):

    schema_text = json.dumps(schema, indent=2)

    system_message = """
        You are an SQL error correction assistant.

        Your task is to correct the provided SQL query using the
        database schema, original question, and database error.

        STRICT RULES:

        1. Use ONLY tables and columns explicitly present in the schema.
        2. Fix the specific error reported in the error message.
        3. Make the MINIMUM changes necessary to correct the SQL.
        4. Preserve the original query structure wherever possible.
        5. Do NOT introduce unnecessary tables or JOIN operations.
        6. Do NOT change valid WHERE conditions or filters.
        7. Do NOT change the intended meaning of the original question.
        8. Use the correct column names from the schema.
        9. Use single quotes for SQL string values.
        10. Ensure all table aliases and column references are valid.
        11. Return ONLY the corrected SQL query.
        12. Do not include explanations, Markdown, or code fences.
    """

    user_message = f"""
    Database Schema:
    {schema_text}

    Original Question:
    {question}

    Incorrect SQL:
    {incorrect_sql}

    Validation Error:
    {error_message}

    Correct the SQL query.
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )


# --------------------------------------------------
# SQL Generation Route
# --------------------------------------------------

@app.post("/generate-sql")
def generate_sql(request: SQLRequest):

    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        # Create model prompt
        prompt = create_prompt(
            request.question,
            request.schema
        )

        # Tokenize input
        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to(device)

        # Generate SQL
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        # Decode only newly generated tokens
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

        generated_sql = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        # Remove Markdown code fences if present
        generated_sql = re.sub(
            r"^```(?:sql)?\s*|\s*```$",
            "",
            generated_sql,
            flags=re.IGNORECASE
        ).strip()

        print("this is generated_sql by the model", generated_sql)

        return {
            "success": True,
            "sql": generated_sql
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@app.post("/correct-sql")
def correct_sql(request: SQLCorrectionRequest):

    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded"
        )

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        prompt = create_correction_prompt(
            request.question,
            request.schema,
            request.incorrect_sql,
            request.error_message
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

        corrected_sql = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        corrected_sql = re.sub(
            r"^```(?:sql)?\s*|\s*```$",
            "",
            corrected_sql,
            flags=re.IGNORECASE
        ).strip()

        print("Corrected SQL:", corrected_sql)

        return {
            "success": True,
            "sql": corrected_sql
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )