# Stance Detection: Encoders vs Decoders

Comparing RoBERTa (encoder) and Mistral-7B (decoder) on political stance detection using the [PStance dataset](https://github.com/FakenewsDetection/PStance). Models are trained on Trump tweets and evaluated zero-shot on Biden and Bernie.

## Structure

```
├── stance_encoder.py            # RoBERTa zero-shot + fine-tune
├── stance_decoder.py            # Mistral-7B zero-shot + QLoRA
├── stance_1shot.py              # Few-shot prompting
├── encoder_embeddings.py        # RoBERTa hidden states → PCA/t-SNE/UMAP
├── decoder_embeddings.py        # Mistral-7B base hidden states → PCA/t-SNE/UMAP
├── qlora_embeddings.py          # QLoRA decoder hidden states → PCA/t-SNE/UMAP
└── interpretability/
    ├── data_audit.py            # Class balance, duplicates, leakage checks
    ├── train_roberta.py         # Fine-tune RoBERTa + cross-target eval
    └── analysis.py              # Linear probe, saliency, attention heatmap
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
python encoder_embeddings.py --model_dir results/ --data_dir data/ --output_dir results/figures/
```

**Decoder (Mistral-7B)**
```bash
python stance_decoder.py
python decoder_embeddings.py --data_dir data/ --output_dir results/figures/
python qlora_embeddings.py --adapter_dir qlora-stance-trump/ --data_dir data/ --output_dir results/figures/
```

**Interpretability**
```bash
python interpretability/data_audit.py --data_dir data/
python interpretability/train_roberta.py --data_dir data/ --output_dir results/
python interpretability/analysis.py --model_dir results/ --data_dir data/ --output_dir results/figures/
```

## Results

| Model | Trump F1 | Biden F1 | Bernie F1 |
|---|---|---|---|
| RoBERTa-large (fine-tuned) | 0.85 | 0.73 | 0.78 |
| Mistral-7B zero-shot | ~0.70 | ~0.83 | ~0.78 |
| Mistral-7B QLoRA | ~0.85 | ~0.79 | ~0.75 |

Training target: Trump. Biden and Bernie are cross-target evaluation.
