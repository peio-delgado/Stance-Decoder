# Stance Detection: Encoders vs Decoders

Comparing RoBERTa (encoder) and Mistral-7B (decoder) on political stance detection using the [PStance dataset](https://github.com/FakenewsDetection/PStance). Models are trained on Trump tweets and evaluated zero-shot on Biden and Bernie.

## Structure

```
├── stance_encoder.py            # RoBERTa zero-shot + fine-tune
├── stance_decoder.py            # Mistral-7B zero-shot + QLoRA
├── stance_1shot.py              # Few-shot prompting
├── train_roberta.py             # Fine-tune RoBERTa + cross-target eval
├── data/                        # PStance CSV files
├── logs/                        # Training logs
├── plots/                       # Plotting scripts
└── interpretability/
    ├── data_audit.py            # Class balance, duplicates, leakage checks
    ├── analysis.py              # Linear probe, saliency, attention heatmap
    ├── encoder_embeddings.py    # RoBERTa hidden states → PCA/t-SNE/UMAP
    ├── decoder_embeddings.py    # Mistral-7B base hidden states → PCA/t-SNE/UMAP
    └── qlora_embeddings.py      # QLoRA decoder hidden states → PCA/t-SNE/UMAP
```

## Setup

```bash
pip install torch transformers peft trl bitsandbytes scikit-learn umap-learn captum matplotlib pandas
```

GPU strongly recommended.

## Usage

**Encoder (RoBERTa)**
```bash
python stance_encoder.py
python train_roberta.py --data_dir data/ --output_dir results/
python interpretability/encoder_embeddings.py --model_dir results/ --data_dir data/ --output_dir results/figures/
```

**Decoder (Mistral-7B)**
```bash
python stance_decoder.py
python interpretability/decoder_embeddings.py --data_dir data/ --output_dir results/figures/
python interpretability/qlora_embeddings.py --adapter_dir qlora-stance-trump/ --data_dir data/ --output_dir results/figures/
```

**Interpretability**
```bash
python interpretability/data_audit.py --data_dir data/
python interpretability/analysis.py --model_dir results/ --data_dir data/ --output_dir results/figures/
```

## Results

| Model | Trump F1 | Biden F1 | Bernie F1 |
|---|---|---|---|
| RoBERTa-large (fine-tuned) | 0.85 | 0.73 | 0.78 |
| Mistral-7B zero-shot | ~0.70 | ~0.83 | ~0.78 |
| Mistral-7B QLoRA | ~0.85 | ~0.79 | ~0.75 |

Training target: Trump. Biden and Bernie are cross-target evaluation.

---

## Interpretability Analysis — How It Works

### Overview

After training the model, we analysed what it actually learnt by examining its internal representations (embeddings). This reveals **why** the model fails on unseen politicians.

### Key Analyses

#### 1. Embedding Space Visualisation (PCA, t-SNE, UMAP)

**What it is:**
- We extracted the model's internal representation for each tweet — a 1,024-dimensional vector
- We compressed these into 2D visualisations so we could see them

**Why three methods?**
- PCA: Linear compression, shows global structure
- t-SNE: Non-linear, shows local neighbourhoods
- UMAP: Balances local and global structure
- **All three show the same pattern** → the pattern is real

**What we see:**
- Red dots (FAVOR) and blue dots (AGAINST) are mixed together throughout
- They do NOT separate into a "red region" and a "blue region"
- This means: the model cannot tell FAVOR from AGAINST in its internal space

**What it means:** The model learnt "Trump candidate patterns," not "what stance means"

---

#### 2. Silhouette Score (The Real Measurement)

**What it is:** A metric that measures how well separated the clusters are.

**How it is calculated:**
For each tweet, we measure:
- Distance to other tweets with the **same** label (FAVOR → FAVOR)
- Distance to tweets with **different** labels (FAVOR → AGAINST)

```
silhouette = (distance_to_different - distance_to_same) / max(distance_to_same, distance_to_different)
```

Range: -1 (completely mixed) to +1 (perfectly separated)

**Our results:**
```
Stance (FAVOR/AGAINST):         0.15  ← WEAK clustering
Candidate (Trump/Biden/Bernie): 0.42  ← MODERATE clustering
Ratio:                          2.7×  ← Candidate is 2.7× stronger
```

**What it means:** The model separates by candidate much better than by stance. It learnt *which politician*, not *what stance*.

---

#### 3. Token Importance (What Words Matter)

**What it is:** We asked the model: "Which words did you use to make your FAVOR classification decision?"

**How we did it:** Used Captum's `IntegratedGradients` to measure each word's importance score.

**Our findings:**
- "Trump" → HUGE importance
- "radical" → HUGE importance
- "patriot" → TINY importance

**What it means:** The model uses candidate-specific words, not words about support or opposition. It learnt to recognise "Trump vocabulary," not the concept of "support."

---

#### 4. Nearest Neighbours (The Smoking Gun)

**What it is:** We created a test tweet with a contradictory label and asked: "What tweets are most similar in embedding space?"

**Our test:**
```
Tweet: "And the craziest part is Trump re-cast the Civil War..."
Label we gave: FAVOR
(But this is inherently negative — a Trump supporter would not say this)
```

**Results:** The model found 5 nearest neighbours. All 5 were AGAINST tweets. Distance: 0.002 (nearly identical).

**What it means:** The model ignored our label and classified based on vocabulary alone. This proves the model does not understand labels — it only understands word patterns.

---

#### 5. Linear Probe (Can We Fix It?)

**What it is:** We trained a simple logistic regression on the embeddings to see if stance information is even present.

**Results:** Mean F1: 0.65 (range: 0.60–0.72). High variance = embeddings are inconsistent for stance.

**What it means:** Stance information exists in the embeddings, but it is so mixed with candidate information that a classifier cannot reliably use it.

---

### The Evidence Chain

```
Token Importance → "Trump" matters, not "patriot"
       ↓
Nearest Neighbours → FAVOR tweet surrounded by AGAINST tweets (distance: 0.002)
       ↓
Silhouette Scores → Candidate clustering 2.7× stronger than stance clustering
       ↓
PCA / t-SNE / UMAP → Visual confirmation: red and blue are mixed
       ↓
Conclusion: Model learnt vocabulary patterns, not stance
```

---

### Why This Matters for the Results

**Performance drop (85% → 73% → 67%):**

| Target | F1 | Why |
|---|---|---|
| Trump | 0.85 | Model knows Trump vocabulary ✓ |
| Biden | 0.73 | Different vocabulary ✗ |
| Bernie | 0.67 | Different vocabulary again ✗✗ |

When the politician changed, the model's learnt patterns broke. It has no abstract concept of "stance" to fall back on — only memorised Trump vocabulary patterns.

---

### Code Reference

All analyses are in `interpretability/analysis.py`:

```python
# Embeddings
extract_embeddings_with_labels()   # line 50
visualise_embeddings()             # line 77

# Silhouette
from sklearn.metrics import silhouette_score
silhouette_score(embeddings_scaled, all_labels)    # stance
silhouette_score(embeddings_scaled, all_targets)   # candidate

# Token importance
compute_token_saliency()           # line 218

# Nearest neighbours
nearest_neighbour_analysis()       # line 302

# Linear probe
linear_probe_stance()              # line 175
```

---

### Key Takeaway

The model did not learn **"what stance means"** — it learnt **"which words appear in Trump's FAVOR/AGAINST tweets."** When the politician changed, the vocabulary changed, and the model failed.

Candidate information dominates the model's internal representations, overshadowing stance.
