"""
Fine-tune RoBERTa on Trump stance, evaluate cross-target (Biden, Bernie).
Usage: python train_roberta.py --data_dir data/ --output_dir results/
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaForSequenceClassification, RobertaTokenizer, Trainer, TrainingArguments
from sklearn.metrics import f1_score

TARGETS   = ['trump', 'biden', 'bernie']
LABEL_MAP = {'FAVOR': 0, 'AGAINST': 1}
MODEL     = 'roberta-large'
MAX_LEN   = 512
BATCH     = 16
EPOCHS    = 3
LR        = 2e-5
SEED      = 42


class StanceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(texts, max_length=MAX_LEN, padding='max_length',
                                   truncation=True, return_tensors='pt')
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.encodings.items()} | \
               {'labels': torch.tensor(self.labels[i])}


def load_split(data_dir, target, split):
    path = Path(data_dir) / f'raw_{split}_{target}.csv'
    if not path.exists():
        return [], []
    import pandas as pd
    df = pd.read_csv(path)
    texts  = df['Tweet'].tolist()
    labels = [LABEL_MAP[s] for s in df['Stance']]
    return texts, labels


def train(data_dir, output_dir):
    tokenizer = RobertaTokenizer.from_pretrained(MODEL)
    model = RobertaForSequenceClassification.from_pretrained(MODEL, num_labels=2)

    # Train on Trump (train + val combined)
    texts, labels = [], []
    for split in ['train', 'val']:
        t, l = load_split(data_dir, 'trump', split)
        texts += t; labels += l
    print(f"Training on {len(texts)} Trump tweets...")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=output_dir, num_train_epochs=EPOCHS,
            per_device_train_batch_size=BATCH, learning_rate=LR,
            seed=SEED, save_strategy='epoch', logging_steps=100,
        ),
        train_dataset=StanceDataset(texts, labels, tokenizer),
    )
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return model, tokenizer


def evaluate(model, tokenizer, data_dir, target, device):
    texts, labels = load_split(data_dir, target, 'test')
    dataset = StanceDataset(texts, labels, tokenizer)
    loader  = DataLoader(dataset, batch_size=BATCH)

    model.eval()
    preds, golds = [], []
    with torch.no_grad():
        for batch in loader:
            out   = model(batch['input_ids'].to(device), batch['attention_mask'].to(device))
            preds += torch.argmax(out.logits, 1).cpu().tolist()
            golds += batch['labels'].tolist()

    f1 = f1_score(golds, preds, average='macro')
    print(f"  {target}: F1 = {f1:.4f}")
    return np.array(preds), np.array(golds), f1


def extract_embeddings(model, tokenizer, data_dir, target, device):
    texts, _ = load_split(data_dir, target, 'test')
    dataset  = StanceDataset(texts, [0]*len(texts), tokenizer)
    loader   = DataLoader(dataset, batch_size=BATCH)

    model.eval()
    embs = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                        output_hidden_states=True)
            embs.append(out.hidden_states[-1][:, 0, :].cpu().numpy())
    return np.vstack(embs)


def main(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, tokenizer = train(args.data_dir, args.output_dir)
    model.to(device)

    results, embeddings = {}, {}
    for target in TARGETS:
        preds, golds, f1 = evaluate(model, tokenizer, args.data_dir, target, device)
        results[target]    = {'f1': f1, 'preds': preds.tolist(), 'labels': golds.tolist()}
        embeddings[target] = extract_embeddings(model, tokenizer, args.data_dir, target, device)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(f'{args.output_dir}/results.json', 'w') as f:
        json.dump({t: {'f1': r['f1']} for t, r in results.items()}, f, indent=2)
    with open(f'{args.output_dir}/embeddings.pkl', 'wb') as f:
        pickle.dump(embeddings, f)
    print(f"\nSaved to {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',   required=True)
    parser.add_argument('--output_dir', required=True)
    main(parser.parse_args())
