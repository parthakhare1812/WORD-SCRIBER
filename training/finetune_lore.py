from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Load Model (Using 4-bit for efficiency)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha = 16,
    lora_dropout = 0.05, # Small dropout helps with creative variation
)

# 3. World-Building Prompt Template
prompt_style = """You are a master lore-keeper and co-writer. 
Stay strictly consistent with the following lore:
{lore_snippet}

### Writing Prompt:
{user_request}

### Canonical Response:
"""

def formatting_prompts_func(examples):
    # This assumes your JSONL has 'lore', 'prompt', and 'output'
    texts = []
    for l, p, o in zip(examples["lore"], examples["prompt"], examples["output"]):
        text = prompt_style.format(lore_snippet=l, user_request=p) + o
        texts.append(text)
    return { "text" : texts, }

dataset = load_dataset("json", data_files="data/lore_training.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 4. Training
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        max_steps = 150,
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_is_bf16_supported(),
        output_dir = "models/lore-assistant-v1",
    ),
)

trainer.train()