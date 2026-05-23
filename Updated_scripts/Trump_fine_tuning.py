import os
os.environ["HF_HOME"] = "/home/pdelgado010/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/home/pdelgado010/.cache/huggingface"
import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

# HELPER FUNCTIONS

def load_data(fnames):
    data = []
    for fname in fnames:
        data.append(pd.read_csv(fname, sep=',', encoding='utf-8'))
    data = pd.concat(data)
    return data

def format_sample(row):
    return f"Tweet: {row['Tweet']}\nTarget: {row['Target']}\nStance: {row['Stance']}"



# DATA LOADING & PREPARATION (TRUMP ONLY)

train_file_trump = "PStance data/raw_train_trump.csv"
val_file_trump = "PStance data/raw_val_trump.csv"

training_trump = load_data([train_file_trump])
val_trump = load_data([val_file_trump])

# Converting to HuggingFace Dataset
train_dataset = Dataset.from_pandas(training_trump)
train_dataset = train_dataset.map(lambda x: {"text": format_sample(x)})

val_dataset = Dataset.from_pandas(val_trump)
val_dataset = val_dataset.map(lambda x: {"text": format_sample(x)})

# Tokenizer Setup
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right" # Crucial change for training stability


# FINE-TUNING SETUP (QLoRA)

# Quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# Load quantized model
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3",
    quantization_config=bnb_config,
    device_map="auto",
)

# Prepare for QLoRA
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)


# TRAINING EXECUTION

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    args=SFTConfig(
        output_dir="./qlora-stance-trump-checkpoints",
        dataset_text_field="text",    
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        fp16=True,

        # Checkpoints strategy
        eval_strategy="epoch",
        save_strategy="epoch", 
        load_best_model_at_end=True,  
        metric_for_best_model="eval_loss",         
        save_total_limit=2,                                          
        
        # Logging configurations
        logging_dir="./logs",
        logging_steps=50,               
        report_to="none",               
        
        # Hyperparameters
        seed=42,
        learning_rate=2e-4,             
        warmup_ratio=0.03,              
        lr_scheduler_type="cosine",
    ),
)

print("Starting QLoRA Fine-Tuning loop on Trump data...")
trainer.train()

# Save final adapter weights and configurations
trainer.save_model("./qlora-stance-trump")
tokenizer.save_pretrained("./qlora-stance-trump")


# Switch padding back to left for generation/evaluation
tokenizer.padding_side = "left"

print("=== Fine-tuned | Trump (in-target) ===")
evaluate(model, tokenizer, testing_trump)

print("=== Fine-tuned | Biden (cross-target) ===")
evaluate(model, tokenizer, testing_biden)

print("=== Fine-tuned | Bernie (cross-target) ===")
evaluate(model, tokenizer, testing_bernie)
