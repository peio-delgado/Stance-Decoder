import os
os.environ["HF_HOME"] = "/home/pdelgado010/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/home/pdelgado010/.cache/huggingface"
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
    data = pd.concat(data)
    return data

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

train_file_bernie = "PStance data/raw_train_bernie.csv"
val_file_bernie = "PStance data/raw_val_bernie.csv"

training_bernie = load_data([train_file_bernie])
val_bernie = load_data([val_file_bernie])

testing_bernie = load_data(["PStance data/raw_test_bernie.csv"])
testing_trump  = load_data(["PStance data/raw_test_trump.csv"])
testing_biden  = load_data(["PStance data/raw_test_biden.csv"])

train_dataset = Dataset.from_pandas(training_bernie)
train_dataset = train_dataset.map(lambda x: {"text": format_sample(x)})

val_dataset = Dataset.from_pandas(val_bernie)
val_dataset = val_dataset.map(lambda x: {"text": format_sample(x)})

tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3",
    quantization_config=bnb_config,
    device_map="auto",
)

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

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    args=SFTConfig(
        output_dir="./qlora-stance-bernie-checkpoints",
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

print("Starting QLoRA Fine-Tuning loop on Bernie data...")
trainer.train()

trainer.save_model("./qlora-stance-bernie")
tokenizer.save_pretrained("./qlora-stance-bernie")

tokenizer.padding_side = "left"

print("=== Fine-tuned | Bernie (in-target) ===")
evaluate(model, tokenizer, testing_bernie)

print("=== Fine-tuned | Trump (cross-target) ===")
evaluate(model, tokenizer, testing_trump)

print("=== Fine-tuned | Biden (cross-target) ===")
evaluate(model, tokenizer, testing_biden)
