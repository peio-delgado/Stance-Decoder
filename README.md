# Stance Detection: Encoders vs Decoders

Comparing RoBERTa (encoder) and Mistral-7B (decoder) on political stance detection using the [PStance dataset](https://github.com/FakenewsDetection/PStance). Models are trained on Trump tweets and evaluated zero-shot on Biden and Bernie.

## Structure

```
├── interpretability/
│   ├── data_audit.py       # Check class balance, duplicates, leakage
│   ├── train_roberta.py    # Fine-tune RoBERTa, cross-target eval
│   └── analysis.py         # Embeddings, linear probe, saliency, attention
├── encoder_embeddings.py   # RoBERTa embedding extraction + visualisation
├── decoder_embeddings.py   # Mistral-7B base embedding extraction + visualisation
└── qlora_embeddings.py     # QLoRA fine-tuned Mistral embedding extraction + visualisation
```

## Setup

```bash
pip install torch transformers peft scikit-learn umap-learn captum matplotlib pandas
```

## Usage

**1. Audit the data**
```bash
python interpretability/data_audit.py --data_dir data/
```

**2. Train RoBERTa (encoder)**
```bash
python interpretability/train_roberta.py --data_dir data/ --output_dir results/
```

**3. Run interpretability analysis**
```bash
python interpretability/analysis.py \
  --model_dir results/ --data_dir data/ --output_dir results/figures/
```

**4. Extract and visualise embeddings**
```bash
# Encoder (RoBERTa)
python encoder_embeddings.py --model_dir results/ --data_dir data/ --output_dir results/figures/

# Decoder base (Mistral-7B)
python decoder_embeddings.py --data_dir data/ --output_dir results/figures/

# Decoder fine-tuned (QLoRA)
python qlora_embeddings.py --adapter_dir qlora-stance-trump/ --data_dir data/ --output_dir results/figures/
```

## Key Results

| Model | Trump F1 | Biden F1 | Bernie F1 |
|---|---|---|---|
| RoBERTa-large | 0.85 | 0.73 | 0.78 |
| Mistral-7B (base) | — | — | — |
| Mistral-7B (QLoRA) | — | — | — |

Training target: Trump. Biden and Bernie are zero-shot cross-target evaluation.
