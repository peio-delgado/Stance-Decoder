import os
# Configure Hugging Face cache directories before imports
os.environ["HF_HOME"] = "/home/pdelgado010/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/home/pdelgado010/.cache/huggingface"

import gc
import torch
import pandas as pd
from datasets import Dataset
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


def load_data(fnames):
    data = []
    for fname in fnames:
        data.append(pd.read_csv(fname, sep=',', encoding='utf-8'))
    return pd.concat(data)

def format_sample(row):
    return f"Tweet: {row['Tweet']}\nTarget: {row['Target']}\nStance: {row['Stance']}"

def get_predicted_label(model, tokenizer, inputs):
    favor_id = tokenizer.encode("FAVOR", add_special_tokens=False)[0]
    against_id = tokenizer.encode("AGAINST", add_special_tokens=False)[0]
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]
    return "FAVOR" if logits[favor_id].item() > logits[against_id].item() else "AGAINST"

def evaluate(model, tokenizer, test_dataset, device="cuda"):
    model.eval()
    predictions = []
    ground_truth = []
    for _, row in test_dataset.iterrows():
        prompt = (f"<s>[INST] You are a stance classification system. "
                  f"Classify the stance as EXACTLY one of: FAVOR, AGAINST.\n\n"
                  f"Tweet: {row['Tweet']}\nTarget: {row['Target']}\n"
                  f"Answer with only one word: FAVOR or AGAINST. [/INST]")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        pred_label = get_predicted_label(model, tokenizer, inputs)
        predictions.append(pred_label)
        ground_truth.append(row["Stance"])
    print(classification_report(ground_truth, predictions, zero_division=0))
    return predictions, ground_truth


# Define our 3 distinct runs (target_name: file_suffix)
experiments = {
    "bernie": "bernie",
    "biden": "biden",
    "trump": "trump"
}

# Pre-load all test sets into memory so they are ready for cross-target evaluation
print("Loading evaluation test sets...")
test_sets = {
    "bernie": load_data(["PStance data/raw_test_bernie.csv"]),
    "biden": load_data(["PStance data/raw_test_biden.csv"]),
    "trump": load_data(["PStance data/raw_test_trump.csv"])
}

# Base model configuration
base_model_id = "mistralai/Mistral-7B-Instruct-v0.3"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)


for run_name, suffix in experiments.items():
    print("\n" + "="*60)
    print(f"Starting pipeline for Target: {run_name.upper()}")
    print("="*60)
    
    # Define paths based on current loop target
    train_file = f"PStance data/raw_train_{suffix}.csv"
    val_file   = f"PStance data/raw_val_{suffix}.csv"
    
    training_df = load_data([train_file])
    val_df      = load_data([val_file])
    
    train_dataset = Dataset.from_pandas(training_df).map(lambda x: {"text": format_sample(x)})
    val_dataset   = Dataset.from_pandas(val_df).map(lambda x: {"text": format_sample(x)})
    
    # Freshly initialize Tokenizer and Model for this run
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    
    # Configure unique directories per target candidate
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        args=SFTConfig(
            output_dir=f"./qlora-stance-{suffix}-checkpoints",
            dataset_text_field="text",    
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            fp16=True,
            eval_strategy="epoch",
            save_strategy="epoch", 
            load_best_model_at_end=True,  
            metric_for_best_model="eval_loss",         
            save_total_limit=2,                                                   
            logging_dir="./logs",
            logging_steps=50,               
            report_to="none",               
            seed=42,
            learning_rate=2e-4,             
            warmup_ratio=0.03,              
            lr_scheduler_type="cosine",
        ),
    )
    
    print(f"Training model on {run_name} data...")
    trainer.train()
    
    # Save the adapter and tokenizer states
    trainer.save_model(f"./qlora-stance-{suffix}")
    tokenizer.save_pretrained(f"./qlora-stance-{suffix}")
    
    # Important: Shift padding to left side for inference generation
    tokenizer.padding_side = "left"
    
    # Run evaluation across all test sets (In-Target and Cross-Target)
    print(f"\n--- Running Evaluations for model fine-tuned on {run_name.upper()} ---")
    
    # 1. In-Target Evaluation
    print(f"=== Fine-tuned | {run_name.upper()} (in-target) ===")
    evaluate(model, tokenizer, test_sets[run_name])
    
    # 2. Cross-Target Evaluations
    for test_name, test_df in test_sets.items():
        if test_name != run_name:
            print(f"=== Fine-tuned | {test_name.upper()} (cross-target) ===")
            evaluate(model, tokenizer, test_df)
            
    print(f"Purging memory from {run_name} model assets...")
    del trainer
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print("VRAM clear. Moving to next target...")
