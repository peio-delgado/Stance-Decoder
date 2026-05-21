"""
Interpretability analysis: embeddings, linear probe, token saliency, attention.
Usage: python analysis.py --model_dir results/model/ --data_dir data/ --output_dir results/
"""
import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from transformers import RobertaForSequenceClassification, RobertaTokenizer
from captum.attr import IntegratedGradients
import umap

TARGETS   = ['trump', 'biden', 'bernie']
LABEL_MAP = {'FAVOR': 0, 'AGAINST': 1}
MAX_LEN   = 512
BATCH     = 16


# ── data ──────────────────────────────────────────────────────────

def load_test(data_dir, target):
    import pandas as pd
    df     = pd.read_csv(Path(data_dir) / f'raw_test_{target}.csv')
    texts  = df['Tweet'].tolist()
    labels = [LABEL_MAP[s] for s in df['Stance']]
    return texts, np.array(labels)


# ── embeddings ─────────────────────────────────────────────────────

def get_embeddings(model, tokenizer, texts, device):
    model.eval()
    embs = []
    for i in range(0, len(texts), BATCH):
        enc = tokenizer(texts[i:i+BATCH], max_length=MAX_LEN, padding=True,
                        truncation=True, return_tensors='pt').to(device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        embs.append(out.hidden_states[-1][:, 0, :].cpu().numpy())
    return np.vstack(embs)


# ── visualisation ──────────────────────────────────────────────────

def plot_2d(coords, labels, targets, title, path):
    colors  = {(0, 0): '#1f77b4', (0, 1): '#aec7e8', (0, 2): '#08519c',
               (1, 0): '#d62728', (1, 1): '#fc8d59', (1, 2): '#8b0000'}
    markers = {0: 'o', 1: 's'}
    fig, ax = plt.subplots(figsize=(8, 6))
    for ti, target in enumerate(TARGETS):
        for label in [0, 1]:
            mask = (targets == ti) & (labels == label)
            ax.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.5,
                       c=colors[(label, ti)], marker=markers[label],
                       label=f"{['FAVOR','AGAINST'][label]}/{target}")
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, markerscale=1.5, ncol=2)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"  saved {path}")


def embed_and_plot(all_embs, all_labels, all_targets, out_dir):
    scaled = StandardScaler().fit_transform(all_embs)
    for method, coords in [
        ('PCA',   PCA(n_components=2, random_state=42).fit_transform(scaled)),
        ('t-SNE', TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(scaled)),
        ('UMAP',  umap.UMAP(n_components=2, random_state=42).fit_transform(scaled)),
    ]:
        plot_2d(coords, all_labels, all_targets, f'RoBERTa — {method}',
                os.path.join(out_dir, f'embedding_{method.lower()}.png'))


# ── linear probe ───────────────────────────────────────────────────

def linear_probe(all_embs, all_labels, out_dir):
    scaled = StandardScaler().fit_transform(all_embs)
    scores = cross_val_score(LogisticRegression(max_iter=1000, random_state=42),
                             scaled, all_labels, cv=5, scoring='f1_macro')
    print(f"  Linear probe F1: {scores.mean():.4f} ± {scores.std():.4f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, 6), scores, color='steelblue', alpha=0.8)
    ax.axhline(scores.mean(), color='navy', linestyle='--', label=f"mean={scores.mean():.3f}")
    ax.set(xlabel='Fold', ylabel='F1 (macro)', title='Linear Probe — 5-fold CV', ylim=(0.5, 0.9))
    ax.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'linear_probe.png'), dpi=150); plt.close()


# ── token saliency ─────────────────────────────────────────────────

def token_saliency(model, tokenizer, texts, labels, target, out_dir, device):
    model.eval()
    attr_by_label = {0: {}, 1: {}}

    for i, (text, label) in enumerate(zip(texts[:50], labels[:50])):
        enc  = tokenizer(text, max_length=MAX_LEN, padding=True, truncation=True, return_tensors='pt').to(device)
        embs = model.roberta.embeddings(enc['input_ids'])
        mask = enc['attention_mask']

        def fwd(inp): return model(inputs_embeds=inp, attention_mask=mask).logits
        attr = IntegratedGradients(fwd).attribute(embs, target=int(label)).sum(2).squeeze().detach().cpu().numpy()

        for token, score in zip(tokenizer.convert_ids_to_tokens(enc['input_ids'][0]), attr):
            if token not in ['<s>', '</s>', '<pad>']:
                attr_by_label[label][token] = attr_by_label[label].get(token, 0) + abs(score)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (label, name, color) in zip(axes, [(0, 'FAVOR', 'steelblue'), (1, 'AGAINST', 'firebrick')]):
        top = sorted(attr_by_label[label].items(), key=lambda x: x[1], reverse=True)[:15]
        tokens, scores = zip(*top) if top else ([], [])
        ax.barh(tokens, scores, color=color, alpha=0.8)
        ax.set_title(f'{target.upper()} — {name}'); ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'saliency_{target}.png'), dpi=150); plt.close()
    print(f"  saved saliency_{target}.png")


# ── attention ──────────────────────────────────────────────────────

def attention_heatmap(model, tokenizer, text, out_dir, device):
    enc = tokenizer(text, max_length=MAX_LEN, return_tensors='pt').to(device)
    with torch.no_grad():
        attn = model(enc['input_ids'], output_attentions=True).attentions[-1][0, 0].cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(enc['input_ids'][0])[:20]
    attn   = attn[:20, :20]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(attn, cmap='Blues')
    ax.set_xticks(range(len(tokens))); ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(tokens))); ax.set_yticklabels(tokens, fontsize=8)
    ax.set_title('Last Layer — Head 0 Attention'); plt.colorbar(im)
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'attention.png'), dpi=150, bbox_inches='tight'); plt.close()
    print("  saved attention.png")


# ── main ───────────────────────────────────────────────────────────

def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("Loading model...")
    model     = RobertaForSequenceClassification.from_pretrained(args.model_dir).to(device)
    tokenizer = RobertaTokenizer.from_pretrained(args.model_dir)

    print("Extracting embeddings...")
    all_embs, all_labels, all_targets = [], [], []
    texts_by_target = {}
    for ti, target in enumerate(TARGETS):
        texts, labels = load_test(args.data_dir, target)
        embs = get_embeddings(model, tokenizer, texts, device)
        all_embs.append(embs); all_labels.append(labels)
        all_targets.append(np.full(len(labels), ti))
        texts_by_target[target] = (texts, labels)
        print(f"  {target}: {embs.shape}")

    all_embs    = np.vstack(all_embs)
    all_labels  = np.concatenate(all_labels)
    all_targets = np.concatenate(all_targets)

    print("Plotting embeddings...")
    embed_and_plot(all_embs, all_labels, all_targets, args.output_dir)

    print("Linear probe...")
    linear_probe(all_embs, all_labels, args.output_dir)

    print("Token saliency (Trump)...")
    texts, labels = texts_by_target['trump']
    token_saliency(model, tokenizer, texts, labels, 'trump', args.output_dir, device)

    print("Attention heatmap...")
    attention_heatmap(model, tokenizer, "President Trump has an America first agenda.",
                      args.output_dir, device)

    print(f"\nAll outputs saved to {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir',  required=True)
    parser.add_argument('--data_dir',   required=True)
    parser.add_argument('--output_dir', required=True)
    main(parser.parse_args())
