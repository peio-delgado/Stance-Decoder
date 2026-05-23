import os
os.environ["HF_HOME"] = "/home/pdelgado010/.cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/home/pdelgado010/.cache/huggingface"
import pandas as pd
import torch
import string
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM

# FUNCTIONS 

def load_data(fnames):
    data = []
    for fname in fnames:
        data.append(pd.read_csv(fname, sep=',', encoding='utf-8'))
    data = pd.concat(data)
    return data

def sample_balanced_examples(df, k):
    group_cols = ["Target", "Stance"]
    grouped = df.groupby(group_cols)
    num_groups = len(grouped)
    
    per_group = k // num_groups
    remainder = k % num_groups 
    
    sampled_dfs = []
    for i, (group_name, group_data) in enumerate(grouped):
        extra = 1 if i < remainder else 0
        allocated_slots = per_group + extra
        
        if allocated_slots > 0:
            n_to_sample = min(allocated_slots, len(group_data))
            sampled_dfs.append(group_data.sample(n_to_sample, random_state=42))
            
    if not sampled_dfs:
        raise ValueError(f"k={k} is too small to sample anything from this dataset.")
        
    return pd.concat(sampled_dfs).sample(frac=1, random_state=42).reset_index(drop=True)

def few_shot_prompt(row, examples):
    prompt = "<s>[INST] You are a stance detection system. Given a tweet and a target, classify the stance as FAVOR or AGAINST. Answer with only one word.\n\n"
    for _, ex in examples.iterrows():
        prompt += f"Tweet: {ex['Tweet']}\nTarget: {ex['Target']}\nStance: {ex['Stance']}\n\n"
    prompt += f"Tweet: {row['Tweet']}\nTarget: {row['Target']}\nStance: [/INST]"
    return prompt

def get_predicted_label(model, tokenizer, inputs):
    favor_id = tokenizer.encode("FAVOR", add_special_tokens=False)[0]
    against_id = tokenizer.encode("AGAINST", add_special_tokens=False)[0]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]
        favor_score = logits[favor_id].item()
        against_score = logits[against_id].item()

    return "FAVOR" if favor_score > against_score else "AGAINST"

def evaluate(model, tokenizer, test_dataset, device="cuda"):
    model.eval()
    predictions = []
    ground_truth = []

    for _, row in test_dataset.iterrows():
        prompt = (f"<s>[INST] You are a stance classification system. "
                  f"Classify the stance as EXACTLY one of: FAVOR, AGAINST.\n\n"
                  f"Tweet: {row['Tweet']}\n"
                  f"Target: {row['Target']}\n"
                  f"Answer with only one word: FAVOR or AGAINST. [/INST]")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        pred_label = get_predicted_label(model, tokenizer, inputs)
        predictions.append(pred_label)
        ground_truth.append(row["Stance"])

    print(classification_report(ground_truth, predictions, zero_division=0))
    return predictions, ground_truth

def evaluate_few_shot(model, tokenizer, test_dataset, examples, device="cuda"):
    model.eval()
    predictions = []
    ground_truth = []

    for _, row in test_dataset.iterrows():
        prompt = few_shot_prompt(row, examples)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        pred_label = get_predicted_label(model, tokenizer, inputs)
        predictions.append(pred_label)
        ground_truth.append(row["Stance"])

    print(classification_report(ground_truth, predictions, zero_division=0))
    return predictions, ground_truth


# DATA LOADING

train_file_trump = "PStance data/raw_train_trump.csv"
train_file_biden  = "PStance data/raw_train_biden.csv"
train_file_bernie = "PStance data/raw_train_bernie.csv"

training_trump = load_data([train_file_trump])
training_biden  = load_data([train_file_biden])
training_bernie = load_data([train_file_bernie])

testing_trump  = load_data(["PStance data/raw_test_trump.csv"])
testing_biden  = load_data(["PStance data/raw_test_biden.csv"])
testing_bernie = load_data(["PStance data/raw_test_bernie.csv"])

# Tokenizer Setup
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.3")
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# Load Base Model
model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.3",
    device_map="auto",
    torch_dtype=torch.float16,
)

# RUN ZERO-SHOT

print("=== Zero-shot | Trump ===")
evaluate(model, tokenizer, testing_trump)

print("=== Zero-shot | Biden ===")
evaluate(model, tokenizer, testing_biden)

print("=== Zero-shot | Bernie ===")
evaluate(model, tokenizer, testing_bernie)


# RUN FEW-SHOT

for k_val in [4, 8, 12]:
    print(f"\n\n================ RUNNING FEW-SHOT k={k_val} ================")
    
    print(f"=== Few-shot k={k_val} | Trump ===")
    ex_trump = sample_balanced_examples(pd.concat([training_biden, training_bernie]), k=k_val)
    evaluate_few_shot(model, tokenizer, testing_trump, ex_trump)

    print(f"=== Few-shot k={k_val} | Biden ===")
    ex_biden = sample_balanced_examples(pd.concat([training_trump, training_bernie]), k=k_val)
    evaluate_few_shot(model, tokenizer, testing_biden, ex_biden)

    print(f"=== Few-shot k={k_val} | Bernie ===")
    ex_bernie = sample_balanced_examples(pd.concat([training_trump, training_biden]), k=k_val)
    evaluate_few_shot(model, tokenizer, testing_bernie, ex_bernie)















