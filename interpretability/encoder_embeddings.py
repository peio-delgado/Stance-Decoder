"""
Extract RoBERTa [CLS] embeddings, plot PCA / t-SNE / UMAP, and analyse
cross-candidate clustering (do Biden/Bernie AGAINST cluster with Trump AGAINST?).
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
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from torch.utils.data import DataLoader, Dataset
from transformers import RobertaForSequenceClassification, RobertaTokenizer
import umap

TARGETS   = ['trump', 'biden', 'bernie']
LABEL_MAP = {'FAVOR': 0, 'AGAINST': 1}
MAX_LEN, BATCH = 512, 16

# Colour per (label, target_idx): blue=FAVOR, red=AGAINST; shade by candidate
PALETTE = {
    (0, 0): '#1f77b4', (0, 1): '#aec7e8', (0, 2): '#08519c',  # FAVOR
    (1, 0): '#d62728', (1, 1): '#fc8d59', (1, 2): '#8b0000',  # AGAINST
}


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
                       c=PALETTE[(label, ti)],
                       label=f"{'FAVOR' if label==0 else 'AGAINST'}/{target}")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=1.5, ncol=2)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"  saved {path}")


def analyse_clustering(all_embs, all_labels, all_targets, scaled):
    """
    Key question: do Biden/Bernie AGAINST tweets cluster with Trump AGAINST,
    or do candidate boundaries dominate stance boundaries?
    """
    print("\n=== Clustering Analysis ===")

    # 1. Tweet counts
    for ti, t in enumerate(TARGETS):
        n = (all_targets == ti).sum()
        favor   = ((all_targets == ti) & (all_labels == 0)).sum()
        against = ((all_targets == ti) & (all_labels == 1)).sum()
        print(f"{t.capitalize()}: {n} tweets  (FAVOR={favor}, AGAINST={against})")

    # 2. Silhouette: does stance or candidate dominate?
    s_stance    = silhouette_score(scaled, all_labels,  sample_size=2000, random_state=42)
    s_candidate = silhouette_score(scaled, all_targets, sample_size=2000, random_state=42)
    print(f"\nSilhouette — stance:    {s_stance:.3f}   (-1=mixed, +1=separated)")
    print(f"Silhouette — candidate: {s_candidate:.3f}")
    print(f"Ratio: candidate is {s_candidate/s_stance:.1f}× stronger than stance")

    # 3. Cross-candidate AGAINST cohesion
    # Are all AGAINST tweets (regardless of politician) closer to each other
    # than they are to FAVOR tweets?
    against_embs = scaled[all_labels == 1]
    favor_embs   = scaled[all_labels == 0]
    against_centroid = against_embs.mean(axis=0, keepdims=True)
    favor_centroid   = favor_embs.mean(axis=0, keepdims=True)

    print("\n--- Cross-candidate AGAINST cohesion ---")
    for ti, t in enumerate(TARGETS):
        mask = (all_targets == ti) & (all_labels == 1)
        if mask.sum() == 0:
            continue
        emb = scaled[mask]
        d_against = cdist(emb, against_centroid, metric='cosine').mean()
        d_favor   = cdist(emb, favor_centroid,   metric='cosine').mean()
        closer = "AGAINST centroid" if d_against < d_favor else "FAVOR centroid"
        print(f"  {t.capitalize()} AGAINST → dist to AGAINST centroid: {d_against:.3f} | "
              f"dist to FAVOR centroid: {d_favor:.3f}  → closer to {closer}")

    # 4. Pairwise AGAINST centroid distances between candidates
    print("\n--- AGAINST centroid distances between candidates ---")
    centroids = {}
    for ti, t in enumerate(TARGETS):
        mask = (all_targets == ti) & (all_labels == 1)
        if mask.sum():
            centroids[t] = scaled[mask].mean(axis=0)
    pairs = [('trump', 'biden'), ('trump', 'bernie'), ('biden', 'bernie')]
    for a, b in pairs:
        if a in centroids and b in centroids:
            d = np.linalg.norm(centroids[a] - centroids[b])
            print(f"  {a.capitalize()} AGAINST ↔ {b.capitalize()} AGAINST: {d:.3f}")

    # 5. AGAINST vs FAVOR within Trump (training distribution check)
    trump_against = scaled[(all_targets == 0) & (all_labels == 1)]
    trump_favor   = scaled[(all_targets == 0) & (all_labels == 0)]
    within_trump  = np.linalg.norm(trump_against.mean(0) - trump_favor.mean(0))
    print(f"\n  Trump AGAINST ↔ Trump FAVOR centroid distance: {within_trump:.3f}")
    print("  (If cross-candidate AGAINST distances are larger than this,")
    print("   candidate boundaries dominate stance boundaries)")


def main(args):
    import pandas as pd
    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model     = RobertaForSequenceClassification.from_pretrained(args.model_dir).to(device)
    tokenizer = RobertaTokenizer.from_pretrained(args.model_dir)

    all_embs, all_labels, all_targets = [], [], []
    for ti, target in enumerate(TARGETS):
        df      = pd.read_csv(f"{args.data_dir}/raw_test_{target}.csv")
        df      = df[df['Stance'].isin(['FAVOR', 'AGAINST'])]
        texts   = df['Tweet'].tolist()
        labels  = np.array([LABEL_MAP[s] for s in df['Stance']])
        embs    = extract_embeddings(model, tokenizer, texts, device)
        all_embs.append(embs); all_labels.append(labels)
        all_targets.append(np.full(len(labels), ti))

    all_embs    = np.vstack(all_embs)
    all_labels  = np.concatenate(all_labels)
    all_targets = np.concatenate(all_targets)
    scaled      = StandardScaler().fit_transform(all_embs)

    analyse_clustering(all_embs, all_labels, all_targets, scaled)

    print("\nPCA...")
    scatter(PCA(2, random_state=42).fit_transform(scaled),
            all_labels, all_targets, 'RoBERTa — PCA',
            f'{args.output_dir}/roberta_pca.png')
    print("t-SNE...")
    scatter(TSNE(2, random_state=42, perplexity=30, max_iter=1000).fit_transform(scaled),
            all_labels, all_targets, 'RoBERTa — t-SNE',
            f'{args.output_dir}/roberta_tsne.png')
    print("UMAP...")
    scatter(umap.UMAP(2, random_state=42).fit_transform(scaled),
            all_labels, all_targets, 'RoBERTa — UMAP',
            f'{args.output_dir}/roberta_umap.png')
    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir',  required=True)
    parser.add_argument('--data_dir',   required=True)
    parser.add_argument('--output_dir', required=True)
    main(parser.parse_args())
