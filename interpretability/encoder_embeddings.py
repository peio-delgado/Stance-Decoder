"""
Extract RoBERTa [CLS] embeddings and plot PCA / t-SNE / UMAP.
Usage: python encoder_embeddings.py --model_dir results/model/ --data_dir data/ --output_dir results/
"""
import argparse
import os

import numpy as np
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaForSequenceClassification, RobertaTokenizer
import umap

TARGETS = ['trump', 'biden', 'bernie']
PALETTE = {
    (0, 0): '#1f77b4', (0, 1): '#aec7e8', (0, 2): '#08519c',
    (1, 0): '#d62728', (1, 1): '#fc8d59', (1, 2): '#8b0000',
}
LABEL_MAP = {'FAVOR': 0, 'AGAINST': 1}
MAX_LEN, BATCH = 512, 16


class TweetDataset(Dataset):
    def __init__(self, texts, tokenizer):
        self.enc = tokenizer(texts, max_length=MAX_LEN, padding='max_length',
                             truncation=True, return_tensors='pt')
    def __len__(self): return self.enc['input_ids'].shape[0]
    def __getitem__(self, i): return {k: v[i] for k, v in self.enc.items()}


def extract_embeddings(model, tokenizer, texts, device):
    model.eval()
    loader = DataLoader(TweetDataset(texts, tokenizer), batch_size=BATCH)
    embs = []
    with torch.no_grad():
        for batch in loader:
            out = model(**{k: v.to(device) for k, v in batch.items()}, output_hidden_states=True)
            embs.append(out.hidden_states[-1][:, 0, :].cpu().numpy())
    return np.vstack(embs)


def scatter(coords, all_labels, all_targets, title, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for ti, target in enumerate(TARGETS):
        for label in [0, 1]:
            mask = (all_targets == ti) & (all_labels == label)
            ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.5,
                       c=PALETTE[(label, ti)], label=f"{'FAVOR' if label==0 else 'AGAINST'}/{target}")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=1.5, ncol=2)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"  saved {path}")


def main(args):
    import pandas as pd
    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model     = RobertaForSequenceClassification.from_pretrained(args.model_dir).to(device)
    tokenizer = RobertaTokenizer.from_pretrained(args.model_dir)

    all_embs, all_labels, all_targets = [], [], []
    for ti, target in enumerate(TARGETS):
        df     = pd.read_csv(f"{args.data_dir}/raw_test_{target}.csv")
        df     = df[df['Stance'].isin(['FAVOR', 'AGAINST'])]
        texts  = df['Tweet'].tolist()
        labels = np.array([LABEL_MAP[s] for s in df['Stance']])
        embs   = extract_embeddings(model, tokenizer, texts, device)
        all_embs.append(embs); all_labels.append(labels)
        all_targets.append(np.full(len(labels), ti))
        print(f"  {target}: {embs.shape}")

    all_embs    = np.vstack(all_embs)
    all_labels  = np.concatenate(all_labels)
    all_targets = np.concatenate(all_targets)
    scaled      = StandardScaler().fit_transform(all_embs)

    print("PCA..."); scatter(PCA(2, random_state=42).fit_transform(scaled),
                             all_labels, all_targets, 'RoBERTa — PCA',
                             f'{args.output_dir}/roberta_pca.png')
    print("t-SNE..."); scatter(TSNE(2, random_state=42, perplexity=30).fit_transform(scaled),
                               all_labels, all_targets, 'RoBERTa — t-SNE',
                               f'{args.output_dir}/roberta_tsne.png')
    print("UMAP..."); scatter(umap.UMAP(2, random_state=42).fit_transform(scaled),
                              all_labels, all_targets, 'RoBERTa — UMAP',
                              f'{args.output_dir}/roberta_umap.png')
    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir',  required=True)
    parser.add_argument('--data_dir',   required=True)
    parser.add_argument('--output_dir', required=True)
    main(parser.parse_args())
