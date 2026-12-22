import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

print("Loading Tokenizers...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading Model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)

if torch.cuda.is_available():
    model = model.to("cuda")
    print("Using GPU:", torch.cuda.get_device_name(0))
else:
    model = model.to("cpu")
    print("Using CPU")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]
)

print("\nAttaching LoRA adapters...")
model = get_peft_model(model, lora_config)

print("\nTrainable parameter information:")
model.print_trainable_parameters()

loar_parameters= [
    name
    for name, parameter in model.named_parameters()
    if parameter.requires_grad
]

print("\nFirst few trainable parameters:")
for name in loar_parameters[:10]:
    print(name)

assert len(loar_parameters) > 0

print("\nLoRA successfully attached!")
