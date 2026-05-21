"""
Extract hidden states from QLoRA fine-tuned Mistral-7B decoder and plot PCA / t-SNE / UMAP.
Usage: python qlora_embeddings.py --adapter_dir qlora-stance-trump/ --data_dir data/ --output_dir results/
"""
import argparse
import os
import warnings
warnings.filterwarnings("ignore")

_nvlib = "/home/drk/.local/lib/python3.14/site-packages/nvidia/cu13/lib"
os.environ["LD_LIBRARY_PATH"] = _nvlib + ":" + os.environ.get("LD_LIBRARY_PATH", "")

import numpy as np
import pandas as pd
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap

TARGETS  = ["Trump", "Biden", "Bernie"]
SPLITS   = ["train", "test", "val"]
MAX_LEN  = 128
PALETTE  = {
    ("FAVOR",   "Trump"):  "#1f77b4", ("FAVOR",   "Biden"):  "#aec7e8",
    ("FAVOR",   "Bernie"): "#08519c", ("AGAINST", "Trump"):  "#d62728",
    ("AGAINST", "Biden"):  "#fc8d59", ("AGAINST", "Bernie"): "#8b0000",
}


def load_test_data(data_dir):
    dfs = []
    for t in [x.lower() for x in TARGETS]:
        for s in SPLITS:
            path = f"{data_dir}/raw_{s}_{t}.csv"
            if os.path.exists(path):
                df = pd.read_csv(path)
                df["Target"] = t.capitalize(); df["split"] = s
                dfs.append(df)
    df = pd.concat(dfs, ignore_index=True)
    return df[(df["Stance"].isin(["FAVOR", "AGAINST"])) & (df["split"] == "test")].reset_index(drop=True)


def extract(df, adapter_dir, save_path, meta_path):
    if os.path.exists(save_path):
        print(f"Loading cached {save_path}")
        emb  = torch.load(save_path, map_location="cpu", weights_only=False).float().numpy()
        meta = torch.load(meta_path, map_location="cpu", weights_only=False)
        return emb, pd.DataFrame({"Tweet": meta["texts"], "Stance": meta["stance_labels"],
                                   "Target": meta["target_labels"]})

    import json
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    base_id = json.load(open(f"{adapter_dir}/adapter_config.json"))["base_model_name_or_path"]
    print(f"Loading {base_id} + adapter...")

    tok = AutoTokenizer.from_pretrained(adapter_dir)
    tok.pad_token = tok.eos_token
    base  = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16,
                                                  device_map="auto",
                                                  max_memory={0: "7300MiB", "cpu": "8000MiB"})
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()

    captured = []
    handle = model.base_model.model.model.layers[-1].register_forward_hook(
        lambda m, i, o: captured.append(o[0].detach().cpu().float())
    )

    embs = []
    for i, text in enumerate(df["Tweet"].tolist()):
        enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(model.device)
        captured.clear()
        with torch.no_grad(): model(**enc)
        mask   = enc["attention_mask"].unsqueeze(-1).float().cpu()
        pooled = (captured[0] * mask).sum(1) / mask.sum(1)
        embs.append(pooled); torch.cuda.empty_cache()
        if i % 200 == 0: print(f"  {i}/{len(df)}")

    handle.remove()
    emb = torch.cat(embs, 0)
    torch.save(emb, save_path)
    torch.save({"texts": df["Tweet"].tolist(), "stance_labels": df["Stance"].tolist(),
                "target_labels": df["Target"].tolist()}, meta_path)
    return emb.numpy(), df


def scatter(coords, df, title, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for (stance, target), c in PALETTE.items():
        mask = (df["Stance"] == stance) & (df["Target"] == target)
        ax.scatter(coords[mask, 0], coords[mask, 1], c=c, s=6, alpha=0.5,
                   linewidths=0, label=f"{stance}/{target}")
    ax.set_title(title, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=2, fontsize=7, ncol=2)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    print(f"  saved {path}")


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    df = load_test_data(args.data_dir)
    emb, df = extract(df, args.adapter_dir,
                      f"{args.output_dir}/qlora_hidden_states.pt",
                      f"{args.output_dir}/qlora_meta.pt")
    print(f"Embeddings: {emb.shape}")

    print("PCA..."); scatter(PCA(2, random_state=42).fit_transform(emb),
                             df, 'QLoRA Mistral-7B — PCA', f'{args.output_dir}/qlora_pca.png')
    print("t-SNE..."); scatter(TSNE(2, random_state=42, perplexity=40).fit_transform(emb),
                               df, 'QLoRA Mistral-7B — t-SNE', f'{args.output_dir}/qlora_tsne.png')
    print("UMAP..."); scatter(umap.UMAP(2, random_state=42, n_neighbors=30).fit_transform(emb),
                              df, 'QLoRA Mistral-7B — UMAP', f'{args.output_dir}/qlora_umap.png')
    print("Done.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter_dir', required=True, help='Path to qlora-stance-trump/ adapter')
    parser.add_argument('--data_dir',    required=True)
    parser.add_argument('--output_dir',  required=True)
    main(parser.parse_args())
